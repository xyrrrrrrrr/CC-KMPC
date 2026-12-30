"""Exercise the actual remote numerical backends before implementing Q1--Q3.

These backend probes do not replace the five model/controller invariant tests
required in Phase 1. No learned controller performance is measured here.
"""

import json
import os
from pathlib import Path
from time import perf_counter

for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
import osqp
from scipy import sparse
from scipy.integrate import solve_ivp
from scipy.stats import chi2
import torch
from threadpoolctl import threadpool_info
import yaml


ROOT = Path(__file__).resolve().parent


def rk4(rhs, x, u, dt, substeps=4):
    state = np.array(x, dtype=np.float64, copy=True)
    step = dt / substeps
    for _ in range(substeps):
        k1 = rhs(state, u)
        k2 = rhs(state + step * k1 / 2, u)
        k3 = rhs(state + step * k2 / 2, u)
        k4 = rhs(state + step * k3, u)
        state += step * (k1 + 2 * k2 + 2 * k3 + k4) / 6
    return state


def scalar_plant_probe(name, cfg):
    constants = cfg["constants"]
    if name == "duffing":
        def rhs(x, u):
            return np.array([x[1], u[0] - constants["c"] * x[1]
                             - constants["k1"] * x[0] - constants["k3"] * x[0] ** 3])
    else:
        def rhs(x, u):
            acceleration = (constants["g"] / constants["l"] * np.sin(x[0])
                            - constants["b"] * x[1]
                            + u[0] / (constants["mass"] * constants["l"] ** 2))
            return np.array([x[1], acceleration])
    start = np.array([0.2, -0.15])
    u = np.array([0.3])
    truth = solve_ivp(lambda t, x: rhs(x, u), (0, cfg["dt"]), start,
                      method="DOP853", rtol=1e-12, atol=1e-14).y[:, -1]
    errors = [float(np.linalg.norm(rk4(rhs, start, u, cfg["dt"], n) - truth))
              for n in (1, 2, 4)]
    assert errors[-1] < 1e-8
    assert errors[1] < errors[0]
    return {"rk4_errors_substeps_1_2_4": errors, "state_after_one_step": truth.tolist()}


def noise_probe(n, seed, count=20000):
    rng = np.random.default_rng(seed)
    radius = 3 * np.sqrt(n)
    variance = chi2.cdf(radius ** 2, n + 2) / chi2.cdf(radius ** 2, n)
    samples = rng.standard_normal((count, n))
    rejected = np.linalg.norm(samples, axis=1) > radius
    while np.any(rejected):
        samples[rejected] = rng.standard_normal((int(rejected.sum()), n))
        rejected = np.linalg.norm(samples, axis=1) > radius
    # This correction makes sigma denote the actual standard deviation after
    # radial truncation, rather than the untruncated Gaussian parameter.
    samples /= np.sqrt(variance)
    covariance = np.cov(samples, rowvar=False)
    c_v = radius / np.sqrt(variance)
    assert np.max(np.linalg.norm(samples, axis=1)) <= c_v
    assert np.max(np.abs(samples.mean(axis=0))) < 0.04
    return {"n": n, "samples": count, "c_v": float(c_v),
            "max_sample_norm_in_sigma_units": float(np.linalg.norm(samples, axis=1).max()),
            "max_abs_mean_in_sigma_units": float(np.abs(samples.mean(axis=0)).max()),
            "empirical_covariance_max_error": float(np.max(np.abs(covariance - np.eye(n))))}


def torch_probe():
    torch.manual_seed(20261205)
    net = torch.nn.Sequential(torch.nn.Linear(2, 8), torch.nn.Tanh(),
                              torch.nn.Linear(8, 5)).double()
    x = torch.randn((8, 2), dtype=torch.float64)
    jac = torch.func.vmap(torch.func.jacrev(net))(x)
    step = 1e-5
    finite = torch.stack([(net(x + step * torch.eye(2)[i])
                           - net(x - step * torch.eye(2)[i])) / (2 * step)
                          for i in range(2)], dim=-1)
    error = float((jac - finite).abs().max())
    assert error < 1e-6
    return {"smooth_activation": "Tanh", "jacrev_vmap_finite_difference_max_error": error}


def osqp_probe():
    # Exercise setup once, upper triangular Hessian updates, box updates,
    # and explicit warm starts using the installed OSQP 0.6 API.
    solver = osqp.OSQP()
    solver.setup(P=sparse.eye(2, format="csc"), q=np.array([-1.0, 1.0]),
                 A=sparse.eye(2, format="csc"), l=-np.ones(2), u=np.ones(2),
                 warm_start=True, verbose=False, eps_abs=1e-9, eps_rel=1e-9, polish=True)
    one = solver.solve()
    solver.update(Px=np.array([2.0, 3.0]), q=np.array([-0.4, 0.9]),
                  l=np.array([-0.6, -0.5]), u=np.array([0.6, 0.5]))
    solver.warm_start(x=one.x, y=one.y)
    two = solver.solve()
    assert one.info.status_val == 1 and two.info.status_val == 1
    error = float(np.max(np.abs(two.x - np.array([0.2, -0.3]))))
    assert error < 1e-7
    return {"solver_version": osqp.__version__, "setups": 1, "updates": 1,
            "statuses": [one.info.status, two.info.status], "analytic_solution_error": error}


def panda_probe(cfg):
    import pybullet as pb
    import pybullet_data
    from hashlib import sha256

    client = pb.connect(pb.DIRECT)
    try:
        pb.setGravity(*cfg["gravity"], physicsClientId=client)
        path = Path(pybullet_data.getDataPath()) / cfg["urdf"]
        robot = pb.loadURDF(str(path), useFixedBase=True, physicsClientId=client)
        movable = [j for j in range(pb.getNumJoints(robot, physicsClientId=client))
                   if pb.getJointInfo(robot, j, physicsClientId=client)[3] >= 0]
        names = [pb.getJointInfo(robot, j, physicsClientId=client)[1].decode() for j in movable]
        assert names[:7] == ["panda_joint%d" % j for j in range(1, 8)]
        q_home = np.array(cfg["home_q"], dtype=float)
        fingers = np.zeros(len(movable) - 7)

        def dynamics(x, torque):
            q = np.r_[x[:7], fingers].tolist()
            v = np.r_[x[7:], fingers].tolist()
            mass = np.asarray(pb.calculateMassMatrix(robot, q, physicsClientId=client))[:7, :7]
            nonlinear = np.asarray(pb.calculateInverseDynamics(
                robot, q, v, np.zeros(len(q)).tolist(), physicsClientId=client))[:7]
            return np.r_[x[7:], np.linalg.solve(mass, torque - nonlinear)]

        q_full = np.r_[q_home, fingers].tolist()
        mass = np.asarray(pb.calculateMassMatrix(robot, q_full, physicsClientId=client))[:7, :7]
        zeros = np.zeros(len(q_full)).tolist()
        hold = np.asarray(pb.calculateInverseDynamics(robot, q_full, zeros, zeros,
                                                       physicsClientId=client))[:7]
        assert np.max(np.abs(mass - mass.T)) < 1e-10
        assert np.linalg.eigvalsh(mass).min() > 0
        assert np.all(np.abs(hold) < cfg["input_limits"])
        initial = np.r_[q_home, np.zeros(7)]
        held = rk4(dynamics, initial, hold, cfg["dt"])
        hold_error = float(np.linalg.norm(held - initial))
        assert hold_error < 1e-9
        applied = hold + np.array([0.2, -0.2, 0.1, 0.1, 0.05, -0.05, 0.03])
        a = rk4(dynamics, initial, applied, cfg["dt"], 2)
        b = rk4(dynamics, initial, applied, cfg["dt"], 4)
        c = rk4(dynamics, initial, applied, cfg["dt"], 8)
        error2, error4 = float(np.linalg.norm(a - c)), float(np.linalg.norm(b - c))
        assert error4 < error2 and error4 < 1e-6
        return {"urdf": str(path), "urdf_sha256": sha256(path.read_bytes()).hexdigest(),
                "actuation": "physical torques", "integration": "explicit RK4; no stepSimulation",
                "movable_joints": names, "mass_min_eigenvalue": float(np.linalg.eigvalsh(mass).min()),
                "gravity_hold_torques": hold.tolist(), "gravity_hold_error": hold_error,
                "rk4_substeps_2_vs_8_error": error2, "rk4_substeps_4_vs_8_error": error4}
    finally:
        pb.disconnect(client)


def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    cfg = yaml.safe_load((ROOT / "configs" / "initial.yaml").read_text())
    start = perf_counter()
    report = {"scope": "Phase 0 backend readiness, not learned Q1--Q3 performance",
              "checks": {}, "errors": {}}
    probes = {
        "duffing_rk4": lambda: scalar_plant_probe("duffing", cfg["systems"]["duffing"]),
        "pendulum_rk4": lambda: scalar_plant_probe("pendulum", cfg["systems"]["pendulum"]),
        "truncated_noise_2d": lambda: noise_probe(2, 2026120501),
        "truncated_noise_14d": lambda: noise_probe(14, 2026120502),
        "torch_autodiff": torch_probe,
        "osqp_update": osqp_probe,
        "panda_torque_rk4": lambda: panda_probe(cfg["systems"]["franka"]),
    }
    for name, probe in probes.items():
        try:
            report["checks"][name] = probe()
            print("PASS", name, flush=True)
        except Exception as error:
            report["errors"][name] = "%s: %s" % (type(error).__name__, error)
            print("FAIL", name, report["errors"][name], flush=True)
    report["threadpools"] = threadpool_info()
    assert all(p["num_threads"] == 1 for p in report["threadpools"])
    report["elapsed_seconds"] = perf_counter() - start
    report["passed"] = not report["errors"]
    output = ROOT / "results" / "phase0"
    output.mkdir(parents=True, exist_ok=True)
    (output / "backend_probe.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    if report["errors"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
