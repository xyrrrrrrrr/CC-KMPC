"""Check zero-noise failures and benchmark the controller without plant actuation."""

import argparse
from itertools import product
from pathlib import Path

import numpy as np
import torch
from scipy.linalg import solve_discrete_are

from run_closed_loop import (EPS_Q, FULL, HORIZON, MODES, NOMINAL, QUADRATIC, R_PHYSICAL,
                             SHIFT, FRANKA_SEEDS, Panda, PendulumCoordinates, controller, infinite_action,
                             load_references, pendulum_step, prepare_case, spectral_radius,
                             simulate, write_json)


def jacobians(plant, x, u, delta):
    a = np.column_stack([(plant(x + p, u) - plant(x - p, u)) / (2 * delta)
                         for p in delta * np.eye(len(x))])
    b = np.column_stack([(plant(x, u + p) - plant(x, u - p)) / (2 * delta)
                         for p in delta * np.eye(len(u))])
    return a, b


@torch.no_grad()
def linearize(case, x, plant):
    u = np.zeros(case.model.m)
    n, h = case.model.n, case.model.h
    x_tensor = torch.from_numpy(x)
    u_tensor = torch.from_numpy(u)
    z = case.model.lift(x_tensor)
    encoder = np.vstack((np.eye(n), case.model.encoder_mean_jacobian(x_tensor).numpy()))
    g = case.model.gain(x_tensor).numpy() if case.mode == "control-lifted" else np.ones(case.model.m)
    B = case.model.coupling(z).numpy()
    A = case.model.predictor_state_jacobian(z, u_tensor).numpy()
    a_true, b_true = jacobians(plant, x, u, 1e-5)
    a_alt, b_alt = jacobians(plant, x, u, 2e-5)
    gain = (case.K @ encoder) / g[:, None]
    A_lifted = A + B @ case.K
    a_mean = (A_lifted @ encoder)[:n]
    a_true_closed = a_true + b_true @ gain

    def closed_loop(x_next):
        return plant(x_next, infinite_action(case, x_next, x))

    e = 1e-5
    observed = np.column_stack([(closed_loop(x + p) - closed_loop(x - p)) / (2 * e)
                                for p in e * np.eye(n)])
    request = infinite_action(case, x, x)
    nominal = controller(case, NOMINAL, 0.)
    stationary = np.repeat(x[None], HORIZON+1, axis=0)

    def stationary_lqt(x_state):
        nominal.reset()
        return nominal.compute_control(x_state, stationary)

    lqt_input_at_reference = stationary_lqt(x)
    lqt_linear = np.column_stack([
        (plant(x+p, stationary_lqt(x+p)) - plant(x-p, stationary_lqt(x-p))) / (2*e)
        for p in e * np.eye(n)
    ])

    q = EPS_Q * np.eye(h)
    q[:n, :n] += case.q
    r = np.array(case.validation["r_ref"]) * (.02 / R_PHYSICAL)
    pre = solve_discrete_are(case.A, case.B, q, r)
    k_alternative = -np.linalg.solve(r + case.B.T @ pre @ case.B, case.B.T @ pre @ case.A)
    a_pilot_r = a_true + b_true @ ((k_alternative @ encoder) / g[:, None])
    out = dict(
        rho_lifted=spectral_radius(A_lifted), rho_true_open=spectral_radius(a_true),
        rho_reencoded=spectral_radius(a_mean),
        rho_true_closed=spectral_radius(a_true_closed),
        rho_true_closed_direct=spectral_radius(observed),
        rho_true_pilot_r=spectral_radius(a_pilot_r),
        rho_nominal_lqt_at_frozen_reference=spectral_radius(lqt_linear),
        nominal_lqt_input_at_reference=(lqt_input_at_reference * case.limit).tolist(),
        fd_delta=1e-5, open_fd_repeat_error=float(max(np.max(abs(a_true - a_alt)), np.max(abs(b_true - b_alt)))),
        closed_direct_error=float(np.max(abs(observed - a_true_closed))),
        true_equilibrium_defect=float(np.linalg.norm(plant(x, u) - x)),
        tangent_invariance_defect=float(np.linalg.norm(A_lifted @ encoder - encoder @ a_mean)),
        gain_norm=float(np.linalg.norm(gain, 2)), recovered_gain=gain.tolist(),
        reference_action_norm=float(np.linalg.norm(request)), g_min=float(g.min()), g_max=float(g.max()),
        latent_gain_norm=float(np.linalg.norm(case.K[:, n:], 2)),
        true_input_jacobian=b_true.tolist(), model_input_jacobian=(B[:n] * g).tolist(),
        true_state_jacobian=a_true.tolist(), closed_true_jacobian=a_true_closed.tolist(),
        reencoded_jacobian=a_mean.tolist(), rho_pilot_r_setting=.02,
    )
    return out


@torch.no_grad()
def dense_lqt_check(case, references):
    """Compare the first action against the dense frozen finite-horizon quadratic."""
    model = case.model
    ctl = controller(case, NOMINAL, 0.)
    n, m, h = model.n, model.m, model.h
    # Reference coordinates are those passed at the associated sample times.
    x = references[0].copy()
    if case.system == "pendulum":
        x = np.array([.08, -.02])
    z = model.lift(torch.from_numpy(x))
    u = torch.from_numpy(ctl.u_warm)
    seq = [z]
    for action in u:
        seq.append(model(seq[-1], action))
    prior = torch.stack(seq[:-1])
    B = model.coupling(prior).numpy()
    g = model.gain(prior[:, :n]).numpy() if case.mode == "control-lifted" else np.ones((HORIZON, m))
    desired = model.lift(torch.from_numpy(references)).numpy()
    dx = np.zeros((h, m * HORIZON), dtype=ctl.Pf.dtype)
    base = z.numpy().astype(ctl.Pf.dtype, copy=True)
    gram = np.zeros((m * HORIZON, m * HORIZON), dtype=ctl.Pf.dtype)
    rhs = np.zeros(m * HORIZON, dtype=ctl.Pf.dtype)
    for i in range(HORIZON + 1):
        weight = ctl.Q if i < HORIZON else ctl.Pf
        gram += dx.T @ weight @ dx
        rhs += dx.T @ weight @ (base - desired[i])
        if i < HORIZON:
            idx = slice(i*m, (i+1)*m)
            gram[idx, idx] += case.r / np.outer(g[i], g[i])
            dx = case.A @ dx
            dx[:, idx] += B[i]
            base = case.A @ base
    command = np.linalg.solve(np.asarray(gram, dtype=float), -np.asarray(rhs, dtype=float))[:m] / g[0]
    actual = ctl.compute_control(x, references)
    difference = float(np.max(abs(actual - np.clip(command, -1., 1.))))
    np.testing.assert_allclose(actual, np.clip(command, -1., 1.), atol=1e-6, rtol=0.)
    return dict(command=command.tolist(), action=actual.tolist(), projected_difference_max=difference,
                warm_initial_gain_error=float(np.max(abs(controller(case, NOMINAL, 0.).K_warm - case.K))))


def reference_alignment(references, targets, achieved, scale):
    velocity = np.gradient(references[:, :7] * scale[:7], .02, axis=0)
    error = np.linalg.norm(achieved - targets, axis=1)
    return dict(ik_rmse_m=float(np.sqrt(np.mean(error**2))), ik_max_error_m=float(error.max()),
                start_ik_error_m=float(error[0]), reference_speed_max_rad_s=float(np.max(abs(velocity))),
                reference_velocity_weighted_norm=float(np.linalg.norm(references[:, 7:])),
                next_step_target_delta_max_m=float(np.linalg.norm(np.diff(targets, axis=0), axis=1).max()))


def millisecond_benchmark(case, refs):
    rows = []
    for method in (NOMINAL, FULL):
        ctl = controller(case, method, .002)
        # Replay successive fixed reference states. Controller warm states shift
        # normally, while plant dynamics and state generation are off the clock.
        samples = []
        for i in range(320):
            k = i * 9
            ctl.compute_control(refs[k], refs[k:k+HORIZON+1])
            if i >= 20:
                samples.append(ctl.diag["timing"])
        timing = np.stack(samples)
        rows.append(dict(mode=case.mode, variant=method, measured=len(timing), warmups=20,
                         mean=timing.mean(0).tolist(), std=timing.std(0, ddof=1).tolist(),
                         p95=np.percentile(timing, 95, axis=0).tolist()))
    return rows


def variant_preflight(case, references):
    """Single-state checks of the four control variants and their shared preview."""
    x = references[0].copy()
    if case.system == "pendulum":
        x = np.array([.08, -.02])
    comparison = controller(case, NOMINAL, .005).compute_control(x, references)
    rows = {}
    for method in (NOMINAL, QUADRATIC, FULL, SHIFT):
        ctl = controller(case, method, .005)
        u = ctl.compute_control(x, references, compare_nominal=True)
        np.testing.assert_allclose(ctl.diag["matched_nominal"], comparison, atol=1e-12)
        assert np.isfinite(u).all() and np.all(abs(u) <= 1.)
        if method in (NOMINAL, QUADRATIC):
            assert np.all(ctl.diag["q_ratios"] == 0.)
        if method == NOMINAL:
            assert np.all(ctl.diag["ratios"] == 0.)
        else:
            assert np.max(ctl.diag["ratios"]) > 0.
        rows[method] = dict(action=u.tolist(), delta_action=float(np.linalg.norm((u - comparison)*case.limit)),
                            rho_R=ctl.diag["ratios"].tolist(), rho_q=ctl.diag["q_ratios"].tolist())
    return rows


def run(args):
    panda = Panda()
    try:
        refs = load_references(args.output, panda)
        reference = np.concatenate([values[0] for values in refs.values()]).mean(0)
        diagnostic = {"linearization": [], "dense_lqt": [], "variant_preflight": [], "references": {}, "latency": [],
                      "velocity_reference_probe": []}
        velocity_traces = {}
        for task, values in refs.items():
            diagnostic["references"][task] = reference_alignment(*values, panda.scale)

        def plant(x, u):
            panda.restart(x)
            return panda.step(u)

        for system, mode in product(("pendulum", "franka"), MODES):
            pendulum = system == "pendulum"
            env = PendulumCoordinates() if pendulum else panda.system
            x_ref = np.zeros(2) if pendulum else reference
            case = prepare_case(args.source, args.heads, mode, system, env, x_ref)
            assert case.validation["passed"], case.validation
            lin = linearize(case, x_ref, pendulum_step if pendulum else plant)
            linearization = dict(system=system, mode=mode, **lin)
            diagnostic["linearization"].append(linearization)
            desired = np.zeros((HORIZON+1, 2)) if pendulum else refs["eight"][0][:HORIZON+1]
            diagnostic["dense_lqt"].append(dict(system=system, mode=mode, **dense_lqt_check(case, desired)))
            diagnostic["variant_preflight"].append(dict(system=system, mode=mode,
                                                        variants=variant_preflight(case, desired)))
            if not pendulum:
                diagnostic["latency"].extend(millisecond_benchmark(case, refs["eight"][0]))
                # The repository IK path contains zero joint velocities. Test
                # the same position path with a differentiable velocity target.
                position_path, targets, _ = refs["eight"]
                velocity_path = position_path.copy()
                velocity_path[:, 7:] = np.gradient(
                    position_path[:, :7] * panda.scale[:7], .02, axis=0) / panda.scale[7:]
                diagnostic["references"]["eight"]["velocity_probe_initial_speed_norm"] = float(
                    np.linalg.norm(velocity_path[0, 7:] * panda.scale[7:]))
                # Preserve the same initial physical joint positions and speeds.
                velocity_path[0, 7:] = position_path[0, 7:]
                measured, traces = simulate(case, "eight", ((NOMINAL, "closed_loop"),),
                                            FRANKA_SEEDS[:1], 0., panda, velocity_path, targets)
                diagnostic["velocity_reference_probe"].extend(measured)
                for trace in traces.values():
                    velocity_traces.update({f"{mode}__{name}": v for name, v in trace.items() if v is not None})
            print(system, mode, "rho physical",
                  lin["rho_reencoded"], lin["rho_true_closed"], lin["rho_true_closed_direct"],
                  "rho with R=.02", lin["rho_true_pilot_r"], flush=True)
        write_json(args.output / "gate_diagnostics.json", diagnostic)
        np.savez_compressed(args.output / "reference_velocity_traces.npz", **velocity_traces)
    finally:
        panda.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--heads", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    run(args)


if __name__ == "__main__":
    main()
