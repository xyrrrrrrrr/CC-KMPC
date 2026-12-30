"""Numerical equivalence and feasibility gates on the saved Stage I/II assets."""

from pathlib import Path

import numpy as np
import pytest
import torch
from scipy.optimize import Bounds, LinearConstraint, minimize

from cc_controller import ChanceConstrainedKMPC, SoftStateQP, condense, input_map
from run_benchmark import Case, Job, NOMINAL, verify_assets
from run_closed_loop import Panda, PendulumCoordinates, pendulum_step

PRIOR = Path("results/closed_loop_detl2_h5_20261203")
DESIGN = Path("results/diag_manifold_dare_20261203/local_physics.json")
MODES = ("bilinear", "control-lifted")


@pytest.fixture(scope="module")
def cases():
    torch.set_num_threads(1)
    records = verify_assets(DESIGN, PRIOR)
    panda = Panda()
    try:
        yield {
            (system, mode): Case(record, panda.system if system == "franka" else PendulumCoordinates())
            for (system, mode), record in records.items()
        }
    finally:
        panda.close()


def make_controller(case, Gamma=None, gamma=None, **kwargs):
    if Gamma is None:
        Gamma = np.vstack((np.eye(case.n)[:1], -np.eye(case.n)[:1]))
    if gamma is None:
        gamma = np.full(len(Gamma), .30/np.pi)
    return ChanceConstrainedKMPC(case.model, case.head, case.q, case.r, case.p,
                                 case.warm_gain, Gamma, gamma, **kwargs)


def explicit(A, bias, coupling, initial, effective):
    rolled = [initial]
    for B, u in zip(coupling, effective):
        rolled.append(A @ rolled[-1] + B @ u + bias)
    return np.asarray(rolled[1:])


@torch.no_grad()
def test_condensed_equals_explicit(cases):
    rng = np.random.default_rng(613)
    errors = []
    for case in cases.values():
        ctl = make_controller(case)
        z = case.model.lift(torch.from_numpy(rng.normal(0., .1, case.n))).numpy()
        lifted_nodes = torch.from_numpy(rng.normal(0., .1, (5, case.h)))
        B = case.model.coupling(lifted_nodes).numpy()
        effective = rng.normal(0., .1, (5, case.m))
        stage_r = np.tile(ctl.R_diag, 5)
        target = rng.normal(0., .02, (5, case.n))
        weight, hessian, g, full = ctl.blocks(input_map(ctl.A, B))
        offset = ctl.Mx @ z + ctl.offset
        reconstructed = offset + full @ effective.ravel()
        exact = explicit(ctl.A, ctl.bias, B, z, effective)
        dev = offset[:, :case.n] - target
        linear = 2 * dev.ravel() @ weight
        constant = np.einsum("ij,ijk,ik->", dev, ctl.QH, dev)
        var = effective.ravel()
        condensed_cost = var @ hessian @ var + linear @ var + constant + np.dot(stage_r, var**2)
        err = exact[:, :case.n] - target
        explicit_cost = np.einsum("ij,ijk,ik->", err, ctl.QH, err) + np.dot(stage_r, var**2)
        explicit_constraint = (exact[:, :case.n] @ ctl.Gamma.T).ravel()
        condensed_constraint = g @ var + (offset[:, :case.n] @ ctl.Gamma.T).ravel()
        errors.extend([np.max(abs(reconstructed-exact)), abs(condensed_cost-explicit_cost),
                       np.max(abs(explicit_constraint-condensed_constraint))])
    print(f"condensed/explicit max={max(errors):.3e}", flush=True)
    assert max(errors) < 1e-10


def test_inactive_constraints_match_lqt(cases):
    errors = []
    for (system, mode), case in cases.items():
        x = np.zeros(case.n)
        for q in (-.006, .0, .006):
            x[0] = q
            refs = np.zeros((6, case.n))
            Gamma = np.eye(case.n)[:1]
            discrete = make_controller(case, Gamma, np.array([1000.]), kappa=0.)
            chance = make_controller(case, Gamma, np.array([1000.]))
            baseline = case.controller(Job(system, mode, 0., NOMINAL, "closed_loop", ()))
            reference = baseline.compute_control(x, refs)
            assert np.max(np.abs(baseline.u_warm)) < .95 and np.max(np.abs(reference)) < .95
            for controller in (discrete, chance):
                actual = controller.compute_control(x, refs)
                errors.append(np.max(abs(actual-reference)))
                assert np.max(controller.diag["slack"]) < 1e-7
    print(f"inactive state and input constraints max={max(errors):.3e}", flush=True)
    assert max(errors) < 1e-4


def test_lifted_precomputation(cases):
    errors = []
    for (system, mode), case in cases.items():
        if mode != "control-lifted":
            continue
        ctl = make_controller(case)
        B = case.model.B.detach().numpy()
        column_map = np.zeros_like(ctl.cached[-1])
        xmap = np.eye(case.h)
        c = np.zeros(case.h)
        for at in range(5):
            xmap = ctl.A @ xmap
            c = ctl.A @ c + ctl.bias
            errors.extend([np.max(abs(xmap-ctl.Mx[at])), np.max(abs(c-ctl.offset[at]))])
            for source in range(at + 1):
                J = B.copy()
                for _ in range(at-source):
                    J = ctl.A @ J
                column_map[at,:,source*case.m:(source+1)*case.m] = J
        weighted, hessian, wall, assembled = ctl.blocks(column_map)
        errors.extend(np.max(np.abs(a-b)) for a,b in zip((weighted,hessian,wall,assembled), ctl.cached))
    print(f"precomputed/online max={max(errors):.3e}", flush=True)
    assert max(errors) < 1e-12


def test_direct_qp_against_scipy():
    H = np.array([[5., .2, .3], [.2, 2., .4], [.3, .4, 2.]])
    R = np.array([.2,.3,.4])
    G = np.array([[1., .3, -.2], [-1., .2, -.3], [.1, .4, 1.]])
    low, high = np.full(3, -1.), np.full(3, 1.)
    q = np.array([-3., -2., -3.])
    qp = SoftStateQP(3, 3, rho1=2., rho2=3.)
    errors = []
    for wall in (np.array([-.11, -.20, .20]), np.array([-.12, -.21, .32])):
        args = np.r_[q, np.full(3,2.)]
        quadratic = np.zeros((6,6))
        quadratic[:3,:3] = H+np.diag(R)
        quadratic[3:,3:] = 3*np.eye(3)
        reference = minimize(lambda v: v @ quadratic @ v+args@v, np.r_[np.zeros(3), .25*np.ones(3)],
                             jac=lambda v: 2*quadratic@v+args,
                             method="SLSQP", options={"ftol":1e-13, "maxiter":500},
                             bounds=Bounds(np.r_[low,np.zeros(3)],np.r_[high,np.full(3,np.inf)]),
                             constraints=LinearConstraint(np.c_[G,-np.eye(3)], -np.inf, wall))
        assert reference.success, reference.message
        fast = qp.solve(q,R,low,high,wall,g=G,hessian=H)
        errors.append(np.max(np.abs(np.r_[fast.effective,fast.slack]-reference.x)))
    print(f"Clarabel/SLSQP max={max(errors):.3e}", flush=True)
    assert max(errors) < 1e-4


def test_recursive_soft_feasibility(cases):
    for mode in MODES:
        ctl = make_controller(cases["pendulum",mode])
        x = np.array([.35/np.pi, .10/8.])
        refs = np.zeros((6,2))
        first_slack, first_inside = 0., None
        for k in range(60):
            u = ctl.compute_control(x, refs)
            assert np.isfinite(u).all() and np.max(np.abs(u)) <= 1.
            if k == 0:
                first_slack = float(ctl.diag["slack"].max())
            x = pendulum_step(x,u)
            if first_inside is None and abs(x[0])*np.pi < .3:
                first_inside = k+1
        print(f"{mode}: first slack={first_slack:.6g}, entry step={first_inside}", flush=True)
        assert first_slack > 1e-4 and first_inside is not None and abs(x[0])*np.pi < .3


def test_directional_margin_is_strictly_monotone(cases):
    gaps = []
    for (_, mode), case in cases.items():
        x = np.zeros(case.n)
        refs = np.zeros((6,case.n))
        values = []
        for kappa, shift in ((1.,0.), (1.6449,0.), (1.6449,.005**2-.002**2)):
            ctl = make_controller(case, kappa=kappa, physical_shift=shift)
            ctl.compute_control(x, refs)
            cov = ctl.diag["covariance"]
            np.testing.assert_array_equal(cov, cov.swapaxes(-1,-2))
            assert np.linalg.eigvalsh(cov).min() > 0.
            values.append(ctl.diag["backoff"])
        for a,b in zip(values,values[1:]):
            gaps.append(float(np.min(b-a)))
    print(f"minimum strict margin increment={min(gaps):.3e}", flush=True)
    assert min(gaps) > 0.

