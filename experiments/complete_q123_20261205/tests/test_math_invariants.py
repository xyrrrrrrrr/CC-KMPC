"""Numerical regression tests for the five manuscript implementation invariants."""

import sys
from pathlib import Path
import numpy as np
import pytest
import torch
from scipy.linalg import block_diag
from scipy.optimize import minimize

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from models import (MeanModel, CovarianceHead, NumpyModel, NumpyCovariance,
                    assemble_covariance)
from controllers import condense, terminal_pair, OODEstimator, SoftQP, KMPC, HardQPInfeasible
from envs import ScalarPlant, PandaPlant
import yaml

ROOT = Path(__file__).resolve().parents[1]
CONFIG = yaml.safe_load((ROOT / "configs/initial.yaml").read_text())
torch.set_num_threads(1)


def seeded_model(mode, seed=17):
    torch.manual_seed(seed)
    model = MeanModel(n=2, m=1, h=7, mode=mode, hidden=(12, 12)).double()
    with torch.no_grad():
        model.B.normal_(std=0.1)
        model.A.weight.mul_(0.9)
        if mode == "bilinear":
            model.Btilde.normal_(std=0.02)
        else:
            model.gate[-1].weight.normal_(std=0.1)
    return model


def test_1_exact_jacobian_numpy_and_finite_difference():
    rng = np.random.default_rng(5)
    errors = []
    for mode in ("bilinear", "control-lifted"):
        model = seeded_model(mode)
        numpy_model = NumpyModel(model)
        x = rng.normal(size=(9, 2))
        xt = torch.from_numpy(x)
        analytic = model.jacobian(xt).detach().numpy()
        autodiff = torch.func.vmap(torch.func.jacrev(model.encoder))(xt).detach().numpy()
        finite = np.stack([(model.encoder(torch.from_numpy(x + 1e-5*np.eye(2)[i])).detach().numpy()
                            - model.encoder(torch.from_numpy(x - 1e-5*np.eye(2)[i])).detach().numpy())
                           / 2e-5 for i in range(2)], axis=-1)
        errors.extend([np.max(abs(analytic-finite)), np.max(abs(analytic-autodiff)),
                       np.max(abs(analytic-numpy_model.jacobian(x)))])
        z = numpy_model.lift(x)
        u = rng.uniform(-0.8, 0.8, (9, 1))
        np.testing.assert_allclose(numpy_model.predict(z, u),
                                   model(torch.from_numpy(z), torch.from_numpy(u)).detach().numpy(), atol=1e-12)
        finite_predictor = np.stack([(numpy_model.predict(z + 1e-5*np.eye(7)[i], u)
                                      - numpy_model.predict(z - 1e-5*np.eye(7)[i], u)) / 2e-5
                                     for i in range(7)], axis=-1)
        np.testing.assert_allclose(numpy_model.state_jacobian(z, u), finite_predictor, atol=1e-9)
        assert model.A.bias is None
        base = model.operator_penalty().item()
        with torch.no_grad():
            if mode == "control-lifted":
                for p in model.gate.parameters():
                    p.add_(0.25)
                assert model.operator_penalty().item() == base
                gains = model.gains(xt)
                assert gains.min() >= 0.5 and gains.max() <= 2
    assert max(errors) < 1e-6
    print("JACOBIAN_MAX_ERROR", max(errors))


def test_2_decoupled_nll_equals_dense_inverse():
    model = seeded_model("control-lifted")
    head = CovarianceHead(model).double()
    torch.manual_seed(19)
    x, u = torch.randn(20, 2, dtype=torch.float64), torch.randn(20, 1, dtype=torch.float64)
    z = model.lift(x)
    jac = model.jacobian(model(z, u)[..., :2])
    residual = torch.randn(20, 7, dtype=torch.float64) * 0.02
    simple = head.nll(residual, z, u, jac)
    diagonal = head.diagonal(z, u).detach().numpy()
    physical = np.stack([np.diag(v[:2]) for v in diagonal])
    covariance = assemble_covariance(physical, diagonal[:, 2:], jac.detach().numpy())
    error = residual.numpy()
    dense = 0.5*(np.einsum("bi,bij,bj->b", error, np.linalg.inv(covariance), error)
                 + np.linalg.slogdet(covariance)[1])
    gap = float(np.max(abs(simple.detach().numpy()-dense)))
    assert gap < 1e-5
    head_numpy = NumpyCovariance(head)
    np.testing.assert_allclose(head_numpy.evaluate(NumpyModel(model), z.detach().numpy(), u.numpy())[0],
                               covariance, rtol=1e-10, atol=1e-12)
    simple.mean().backward()
    assert all(torch.isfinite(p.grad).all() for p in head.parameters() if p.grad is not None)
    print("NLL_DENSE_GAP", gap)


def test_3_horizon_one_manifold_dare_identity():
    model = seeded_model("control-lifted")
    with torch.no_grad():
        # Deliberately non-invariant off-manifold blocks.
        model.A.weight[:2, :2] = torch.tensor([[1.02, 0.05], [0.01, 0.97]], dtype=torch.float64)
        model.B[:2, 0] = torch.tensor([0.01, 0.2], dtype=torch.float64)
    nm = NumpyModel(model)
    pair = terminal_pair(nm, np.diag([5.0, 1.0]), np.diag([0.2]))
    B, P = pair["Bstar"], pair["Pf"]
    K0 = -np.linalg.solve(pair["Rstar"] + B.T @ P @ B, B.T @ P @ nm.A)
    error = float(np.linalg.norm(K0 @ pair["Jphi"] - pair["Kx"]))
    assert error < 1e-8 and pair["radius"] < 1
    assert np.linalg.norm(nm.A @ pair["Jphi"] - pair["Jphi"] @ pair["Ax"]) > 0.001
    print("H1_GAIN_IDENTITY_ERROR", error, "RADIUS", pair["radius"])


def test_4_cached_condensation_matches_explicit_qp():
    rng = np.random.default_rng(33)
    model = seeded_model("control-lifted")
    nm = NumpyModel(model)
    horizon = 4
    Mz, Mxi = condense(nm.A, np.broadcast_to(nm.B, (horizon, nm.h, nm.m)))
    explicit_z = np.zeros_like(Mz)
    explicit_u = np.zeros_like(Mxi)
    for i in range(horizon):
        for column in range(nm.h):
            state = np.eye(nm.h)[column]
            for _ in range(i+1):
                state = nm.A @ state
            explicit_z[i*nm.h:(i+1)*nm.h, column] = state
        for column in range(horizon):
            state = np.zeros(nm.h)
            for step in range(i+1):
                state = nm.A @ state + nm.B[:, 0] * float(step == column)
            explicit_u[i*nm.h:(i+1)*nm.h, column] = state
    QH = block_diag(*([np.eye(nm.h)] * horizon))
    z = rng.normal(size=nm.h)
    reference = rng.normal(size=horizon*nm.h)
    R = np.diag(rng.uniform(0.2, 0.5, horizon))
    gamma = np.kron(np.eye(horizon), np.eye(2, nm.h))
    G, Ge = gamma @ Mxi, gamma @ explicit_u
    b = np.full(2*horizon, 5.0)
    H, He = Mxi.T @ QH @ Mxi + R, explicit_u.T @ QH @ explicit_u + R
    f, fe = Mxi.T @ QH @ (Mz @ z-reference), explicit_u.T @ QH @ (explicit_z @ z-reference)
    cached, explicit = SoftQP(horizon, len(b)), SoftQP(horizon, len(b))
    one = cached.solve(H, f, G, b, -np.ones(horizon), np.ones(horizon))[0]
    two = explicit.solve(He, fe, Ge, b, -np.ones(horizon), np.ones(horizon))[0]
    gap = float(np.max(abs(one-two)))
    assert gap < 1e-6
    unconstrained = -np.linalg.solve(He, fe)
    # A separate SciPy optimizer checks the physical objective, independently
    # of both OSQP matrix construction paths and objective unit conversion.
    independent = minimize(lambda u: float(u@He@u + 2*fe@u),
                           np.clip(unconstrained, -1, 1),
                           jac=lambda u: 2*(He@u+fe), method="SLSQP",
                           bounds=[(-1, 1)]*horizon,
                           constraints=[dict(type="ineq", fun=lambda u: b-Ge@u,
                                             jac=lambda u: -Ge)],
                           options={"ftol": 1e-13, "maxiter": 1000})
    assert independent.success
    np.testing.assert_allclose(one, independent.x, atol=1e-6)
    cached.solve(H + 0.1*np.eye(horizon), f, G, b-0.1, -np.ones(horizon), np.ones(horizon))
    assert cached.setup_count == 1 and cached.update_count == 1
    np.testing.assert_allclose(Mxi, explicit_u, atol=1e-13)
    print("CACHED_EXPLICIT_OPTIMUM_GAP", gap)


def test_5_ood_projection_soft_qp_and_input_feasibility():
    rng = np.random.default_rng(29)
    estimator = OODEstimator(2, 0.1, 0.03)
    qp = SoftQP(3, 8)
    for scale in (0.01, 1.0, 10.0, 100.0):
        for _ in range(6):
            shift = estimator.update(rng.normal(size=2)*scale, np.eye(2)*0.001)
            eig = np.linalg.eigvalsh(shift)
            assert eig.min() >= -1e-12 and eig.max() <= 0.03+1e-12
            G = rng.normal(size=(8, 3))
            b = rng.uniform(-3, 1, 8)
            action, slack, info = qp.solve(np.eye(3), rng.normal(size=3), G, b,
                                           -0.5*np.ones(3), 0.5*np.ones(3))
            assert np.isfinite(action).all()
            assert np.all(action >= -0.5) and np.all(action <= 0.5)
            assert np.all(G @ action - slack <= b + 1e-8) and np.all(slack >= 0)
    assert qp.setup_count == 1 and qp.update_count == 23
    hard = SoftQP(1, 1, hard=True)
    action = hard.solve(np.eye(1), np.array([-2.0]), np.ones((1, 1)),
                        np.array([0.2]), np.array([-1.0]), np.array([1.0]))[0]
    assert action[0] <= 0.2 + 1e-8
    with pytest.raises(HardQPInfeasible):
        hard.solve(np.eye(1), np.zeros(1), np.ones((1, 1)),
                   np.array([-2.0]), np.array([-1.0]), np.array([1.0]))
    model = NumpyModel(seeded_model("control-lifted"))
    plant = ScalarPlant("pendulum", CONFIG["systems"]["pendulum"])
    controller = KMPC(model, NumpyCovariance(constant=np.eye(model.h)*0.01),
                      plant, CONFIG["controller"], horizon=3, ood=True)
    reference = np.zeros((4, 2))
    for x in (np.zeros(2), np.array([2.0, -3.0]), np.array([-4.0, 5.0])):
        action = controller.compute(x, reference)
        assert np.all(np.abs(action) <= plant.limit)
    assert controller.qp.setup_count == 1 and controller.qp.update_count == 2
    print("OOD_EIGENVALUE_CAP", estimator.cap, "SOFT_QP_EXTREME_CASES", 24)


def test_panda_gravity_compensation_static_equilibria():
    plant = PandaPlant(CONFIG["systems"]["franka"])
    try:
        home = np.asarray(CONFIG["systems"]["franka"]["home_q"])
        for displacement in (0.0, 0.05, -0.04):
            x = np.r_[home+displacement, np.zeros(7)]
            following = plant.step(x, np.zeros(7))
            np.testing.assert_allclose(following, x, atol=1e-12)
        moving = np.r_[home, np.linspace(-0.2, 0.2, 7)]
        M, coriolis = plant.mass_coriolis(moving)
        assert np.linalg.eigvalsh(M).min() > 0 and np.linalg.norm(coriolis) > 0
        np.testing.assert_allclose(plant.rhs(moving, coriolis)[7:], 0, atol=1e-12)
    finally:
        plant.close()
