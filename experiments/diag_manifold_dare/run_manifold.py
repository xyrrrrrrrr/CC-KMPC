"""Replay the saved zero-noise gate with physical DARE and finite-Q terminals."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch
from scipy.linalg import solve_discrete_are

from controller import CautiousLQTController
from diagnose_gate import jacobians
from run_closed_loop import (
    EPS_Q, FRANKA_SEEDS, FRANKA_STEPS, HEAD, PENDULUM_SEEDS, PENDULUM_STEPS,
    Panda, initial_state, load_head, load_model, load_references, pendulum_step,
    spectral_radius, step_matrices, wrap_angle,
)

MANIFOLD = "Manifold-DARE-LQT"
FINITE = "Finite-Q-LQT"
ANCHOR = "Phys-LQR"
STEP = 1e-5


class PhysicalCase:
    def __init__(self, record, panda, reference):
        self.system, self.mode, self.seed = (record[k] for k in ("system", "mode", "seed"))
        self.panda = panda if self.system == "franka" else None
        self.reference = reference
        np.testing.assert_allclose(reference, record["reference_norm"], rtol=0., atol=1e-14)
        weights, cov = (Path(record[k]) for k in ("stage1_path", "stage2_path"))
        for path, key in ((weights, "stage1_sha256"), (cov, "stage2_sha256")):
            assert sha256(path.read_bytes()).hexdigest() == record[key], str(path)
        self.model = load_model(weights.parent, self.system, self.mode, torch.device("cpu")).double()
        self.head = load_head(cov.parents[5], self.system, self.mode, HEAD, self.seed, self.model)
        self.n, self.m, self.h = self.model.n, self.model.m, self.model.h
        self.zero_u, self.zero_x = np.zeros(self.m), np.zeros(self.n)
        self.q, self.r, self.scale, self.limit, self.r_phys = (
            np.asarray(record[k]) for k in ("q", "r", "scale", "physical_input_limit", "r_phys")
        )
        if self.panda is None:
            self.lo, self.hi = -np.ones(self.n), np.ones(self.n)
        else:
            sys, env = self.panda.system, self.panda.env
            self.lo = sys.norm(np.r_[env.joint_low, env.joint_vel_low])
            self.hi = sys.norm(np.r_[env.joint_high, env.joint_vel_high])

        x = torch.from_numpy(reference)
        z = self.model.lift(x)
        tangent = np.vstack((np.eye(self.n), self.model.encoder_mean_jacobian(x).numpy()))
        a = self.model.predictor_state_jacobian(z, torch.from_numpy(self.zero_u)).numpy()
        b = self.model.coupling(z).numpy()
        g = self.gain(x)
        ax, bx = (a @ tangent)[:self.n], b[:self.n]
        bu = bx * g
        r = self.r / np.outer(g, g)
        np.testing.assert_allclose(r, record["r_ref"], rtol=1e-12, atol=1e-15)
        regularizer = EPS_Q if self.panda is not None and np.any(np.diag(self.q) == 0.) else 0.
        q_dare = self.q + regularizer * np.eye(self.n)
        self.p = solve_discrete_are(ax, bx, q_dare, r)
        self.k = -np.linalg.solve(r + bx.T @ self.p @ bx, bx.T @ self.p @ ax)
        closed = ax + bx @ self.k
        residual = self.p - (q_dare + self.k.T @ r @ self.k + closed.T @ self.p @ closed)
        rho_model = spectral_radius(closed)
        assert rho_model < 1. and np.linalg.norm(residual) < 1e-7
        self.warm_gain = np.zeros((self.m, self.h))
        self.warm_gain[:, :self.n] = self.k
        self.p_term = np.zeros((self.h, self.h))
        self.p_term[:self.n, :self.n] = self.p
        self.q_term = np.zeros_like(self.p_term)
        self.q_term[:self.n, :self.n] = self.q

        at, bt = jacobians(self.plant, reference, self.zero_u, STEP)
        at2, bt2 = jacobians(self.plant, reference, self.zero_u, 2 * STEP)
        predicted = self.model(z, torch.from_numpy(self.zero_u)).numpy()
        drift = predicted[:self.n] - reference
        self.diagnostics = dict(
            system=self.system, mode=self.mode, checkpoint_seed=self.seed,
            weights={k: record[k] for k in ("stage1_path", "stage1_sha256", "stage2_path", "stage2_sha256")},
            reference_norm=reference, g_ref=g, Ax=ax, Bx=bx, Bx_physical=bu, A_true=at, B_true=bt,
            J_z=a, J_lift=tangent, Q_n=self.q, R_n=self.r, R_ref=r, P_x=self.p, K_x=self.k,
            Q_regularizer=regularizer, trace_P=float(self.p.trace()), dare_residual=float(np.linalg.norm(residual)),
            A_rel=float(np.linalg.norm(ax - at) / np.linalg.norm(at)),
            B_rel=float(np.linalg.norm(bu - bt) / np.linalg.norm(bt)),
            rho_model_open=spectral_radius(ax), rho_true_open=spectral_radius(at),
            rho_model_closed=rho_model, latent_mean_norm=float(torch.linalg.norm(z[self.n:])),
            model_drift=drift, model_drift_norm=float(np.linalg.norm(drift)),
            true_open_drift_norm=float(np.linalg.norm(self.plant(reference, self.zero_u) - reference)),
            fd_step=STEP, fd_repeat_max=float(max(abs(at-at2).max(), abs(bt-bt2).max())),
            policies={},
        )

    def gain(self, x):
        if self.mode == "control-lifted":
            return self.model.gain(x).numpy()
        return np.ones(self.m)

    def plant(self, x, u):
        if self.panda is not None:
            self.panda.restart(x)
        return step_matrices(self.panda, x, u, self.zero_x)

    def controller(self, method, horizon):
        if method == ANCHOR:
            return None
        terminal = self.p_term if method == MANIFOLD else self.q_term
        return CautiousLQTController(
            self.model, self.head, self.q, self.r, terminal, self.lo, self.hi,
            horizon=horizon, initial_gain=self.warm_gain,
            enable_cautious_cov=False, enable_linear_cautious=False, kappa_safe=0.,
            project_reference=False, jacobian_rollout_mode="closed_loop",
        )

    def action(self, ctl, x, refs):
        if ctl is not None:
            return ctl.compute_control(x, refs)
        xi = self.k @ (x - refs[0])
        return np.clip(xi / self.gain(torch.from_numpy(x)), -1., 1.)

    def local_closed(self, ctl, horizon):
        x = self.reference
        refs = np.repeat(x[None, :], horizon + 1, axis=0)

        def action(state):
            if ctl is not None:
                ctl.reset()
            return self.action(ctl, state, refs)

        def closed(state):
            return self.plant(state, action(state))

        def fd(step):
            return np.column_stack([
                (closed(x + d) - closed(x - d)) / (2 * step) for d in step * np.eye(self.n)
            ])

        a, repeat = fd(STEP), fd(2 * STEP)
        return dict(rho_sim=spectral_radius(a), A_sim_closed=a,
                    fd_repeat_max=float(np.max(np.abs(a - repeat))),
                    normalized_ref_input=action(x), physical_ref_input=action(x) * self.limit,
                    true_closed_ref_drift_norm=float(np.linalg.norm(closed(x) - x)))

    def simulate(self, ctl, horizon, refs, targets, seed):
        nsteps = PENDULUM_STEPS if self.panda is None else FRANKA_STEPS
        x = initial_state(self.system, seed, refs)
        padded = np.concatenate((refs, np.repeat(refs[-1:], horizon - 1, axis=0)))
        states, actions = [x], []
        if ctl is not None:
            ctl.reset()
        if self.panda is not None:
            self.panda.restart(x)
            positions = [self.panda.env.get_state()[:3]]
        failure = None
        for k in range(nsteps):
            try:
                u = self.action(ctl, x, padded[k:k+horizon+1])
                if not np.isfinite(u).all() or np.any(np.abs(u) > 1.):
                    raise FloatingPointError("Invalid applied input")
                x = step_matrices(self.panda, x, u, self.zero_x)
                if not np.isfinite(x).all():
                    raise FloatingPointError("Nonfinite simulator state")
                states.append(x)
                actions.append(u * self.limit)
                if self.panda is not None:
                    positions.append(self.panda.env.get_state()[:3])
            except (RuntimeError, ValueError, FloatingPointError, np.linalg.LinAlgError) as exc:
                failure = f"step {k}: {type(exc).__name__}: {exc}"
                break
        states = np.asarray(states)
        actions = np.asarray(actions).reshape(-1, self.m)
        count = len(actions)
        completed = count == nsteps and failure is None
        row = dict(seed=seed, steps=count, completed=completed, failure=failure,
                   input_cost=float(np.einsum("bi,ij,bj->", actions, self.r_phys, actions)))
        trace = dict(states=states, actions=actions)
        if self.panda is None:
            errors = states * self.scale
            errors[:, 0] = wrap_angle(errors[:, 0])
            tail = float(np.mean(np.square(errors[-20:]).sum(1)))
            row.update(tail=tail, angle_rmse=float(np.sqrt(np.mean(errors[1:, 0]**2))) if count else None,
                       passed=completed and tail <= .01)
        else:
            positions = np.asarray(positions)
            errors = np.linalg.norm(positions - targets[:count+1], axis=1)
            rmse = float(np.sqrt(np.mean(errors[1:]**2))) if count else None
            row.update(rmse_m=rmse, max_error_m=float(errors[1:].max()) if count else None,
                       passed=completed and rmse <= .03)
            trace["ee"] = positions
        return row, trace


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False, default=lambda x: x.tolist()) + "\n")


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prior", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    args.output.mkdir(parents=True, exist_ok=True)
    previous = json.loads((args.prior / "step0.json").read_text())
    assert len(previous["dare"]) == 4 and (args.prior / "references.npz").is_file()
    panda = Panda()
    audits, rows, traces = [], [], {}
    try:
        refs = load_references(args.prior, panda)
        mean = np.concatenate([ref for ref, _, _ in refs.values()]).mean(0)
        traces.update(eight_references=refs["eight"][0], eight_targets=refs["eight"][1])
        for record in previous["dare"]:
            franka = record["system"] == "franka"
            reference = mean if franka else np.zeros(2)
            case = PhysicalCase(record, panda, reference)
            audit = case.diagnostics
            audits.append(audit)
            print(f"{case.system} {case.mode} local: A err {audit['A_rel']:.6f}, "
                  f"B err {audit['B_rel']:.6f}, tr(P) {audit['trace_P']:.6f}", flush=True)
            references, targets = refs["eight"][:2] if franka else (np.zeros((PENDULUM_STEPS + 1, 2)), None)
            seeds = FRANKA_SEEDS[:1] if franka else PENDULUM_SEEDS[:10]
            policies = [(MANIFOLD, 5), (FINITE, 5), (ANCHOR, 0)]
            if franka:
                policies.append((MANIFOLD, 1))
            manifold_passed = False
            for method, horizon in policies:
                if horizon == 1 and not manifold_passed:
                    continue
                ctl = case.controller(method, horizon)
                local = case.local_closed(ctl, horizon)
                audit["policies"][f"{method}__H{horizon}"] = local
                current = []
                for seed in seeds:
                    row, trace = case.simulate(ctl, max(horizon, 1), references, targets, seed)
                    row.update(system=case.system, mode=case.mode, method=method, horizon=horizon)
                    current.append(row)
                    key = f"{case.system}__{case.mode}__{method}__H{horizon}__{seed}"
                    traces.update({f"{key}__{name}": value for name, value in trace.items()})
                rows.extend(current)
                passed = all(row["passed"] for row in current)
                if method == MANIFOLD and horizon == 5:
                    manifold_passed = passed
                metrics = ("rmse_m", "max_error_m", "input_cost") if franka else ("angle_rmse", "tail", "input_cost")
                means = {key: np.mean([r[key] for r in current if r[key] is not None]) for key in metrics}
                print(f"{case.system} {case.mode} {method} H={horizon} "
                      f"rho_sim={local['rho_sim']:.8f}, passed={sum(r['passed'] for r in current)}/{len(current)}, "
                      f"{means}", flush=True)
                write_json(args.output / "local_physics.json", audits)
                write_json(args.output / "episodes.json", rows)
        np.savez_compressed(args.output / "traces.npz", **traces)
        base = [r for r in rows if r["method"] == MANIFOLD and r["horizon"] == 5]
        assert len(base) == 22
        print("STEP 0", "PASS" if all(r["passed"] for r in base) else "FAIL", flush=True)
    finally:
        panda.close()


if __name__ == "__main__":
    main()

