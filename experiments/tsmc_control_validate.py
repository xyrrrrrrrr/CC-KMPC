"""Section V finite-horizon frozen-coupling controller and paired ablations.

No legacy controller gain helper is used: the first action uses P_1 from the
backward recursion. A Gauss-Newton PSD covariance sensitivity implements the
surrogate Q_eff in the manuscript (not an exact solution of covariance MPC).
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import time
from typing import TYPE_CHECKING

import numpy as np
import torch
from tsmc_moments import Moments, System

if TYPE_CHECKING:
    from tsmc_koopman_kalman import RefinementConfig, RolloutMoments


def riccati_gains(A, B, Q, R, terminal, horizon):
    """Return K_x, K_r for the FIRST action in a horizon of length H."""
    if horizon < 1:
        raise ValueError('horizon must be positive')
    P = terminal.copy()
    for _ in range(horizon-1):
        S = R+B.T@P@B
        P = Q+A.T@P@A-(A.T@P@B)@np.linalg.solve(S, B.T@P@A)
        P = (P+P.T)*.5
    Kr = -np.linalg.solve(R+B.T@P@B, B.T@P)
    return Kr@A, Kr


def affine_preview_gain(A: np.ndarray, B: np.ndarray, Q: np.ndarray, R: np.ndarray,
                        terminal: np.ndarray, offsets: np.ndarray) -> np.ndarray:
    """First-action adjustment for the previewed affine offsets in frozen dynamics."""
    P = terminal.copy()
    linear = np.zeros(len(A))
    for step in range(len(offsets) - 1, -1, -1):
        H = R + B.T @ P @ B
        Kx = -np.linalg.solve(H, B.T @ P @ A)
        shifted = P @ offsets[step] + linear
        if step == 0:
            return -np.linalg.solve(H, B.T @ shifted)
        linear = (A + B @ Kx).T @ shifted
        P = Q + A.T @ P @ (A + B @ Kx)
        P = (P + P.T) * 0.5
    raise ValueError("Preview must contain at least one offset")


class Controller:
    def __init__(self, checkpoint, horizon=30, r=.02, uncertainty=0., residual_alpha=0., constant=False, static_sensitivity=None,
                 *, refinement: RefinementConfig | None = None):
        saved = torch.load(checkpoint, map_location='cpu', weights_only=False)
        cfg = saved['config']; system = System('damping')
        try:
            self.model = Moments(system, cfg['latent'], cfg['rank'], cfg.get('cov_floor', 1e-10))
            self.model.load_state_dict(saved['model']); self.model.eval(); self.model.requires_grad_(False)
            self.scale, self.limit = system.scale.copy(), system.limit.copy()
        finally:
            system.close()
        self.mode = cfg['mode']
        self.horizon, self.uncertainty, self.alpha, self.constant = horizon, uncertainty, residual_alpha, constant
        self.static_sensitivity = static_sensitivity
        self.A = self.model.net.lA.weight.detach().numpy().copy()
        self.B0 = self.model.net.lB0.weight.detach().numpy().copy()
        self.Bb = self.model.net.lBbilinear.weight.detach().numpy().reshape(self.model.h, 1, self.model.h).copy()
        self.B = self.model.net.lB.weight.detach().numpy().copy()
        self.Q = np.zeros_like(self.A)
        self.Q[:2, :2] = np.diag(np.array([5., .1])*self.scale**2)
        self.R = np.diag(r*self.limit**2)
        self.Pf = self.Q.copy()
        self.refinement = refinement
        self.local = None
        if refinement is not None and refinement.enable_local_adapt:
            from tsmc_koopman_kalman import LocalOperator

            self.local = LocalOperator(self.model.h, refinement)
        self.reset()
        self.zref = self.lift(np.zeros(2))
        # Covariance-head derivative is computed analytically for the tanh MLP.
        self.W1, self.b1 = [a.detach().numpy().copy() for a in (self.model.cov_head[0].weight, self.model.cov_head[0].bias)]
        self.W2, self.b2 = [a.detach().numpy().copy() for a in (self.model.cov_head[2].weight, self.model.cov_head[2].bias)]
        self.cs = self.model.cov_scale.detach().numpy().copy()

    def lift(self, x):
        with torch.no_grad():
            return self.model.lift(torch.as_tensor(x/self.scale, dtype=torch.float64)).numpy()

    def covariance_features(self, z, u):
        """f such that tr(Sigma)=||f||²+constant; J is df/dz at fixed u."""
        hidden = np.tanh(self.W1@np.r_[z, u]+self.b1)
        raw = self.W2@hidden+self.b2
        derivative = (self.W2*(1-hidden**2)[None, :])@self.W1[:, :self.model.h]
        split = self.model.h*self.model.rank
        factor_scale = np.repeat(self.cs, self.model.rank)
        factor = raw[:split]*factor_scale
        factor_jac = derivative[:split]*factor_scale[:, None]
        d = raw[split:]
        root = np.sqrt(np.logaddexp(0, d)+1e-8)
        sigmoid = np.exp(-np.logaddexp(0, -d))
        diagonal = root*self.cs
        diagonal_jac = derivative[split:]*(self.cs*sigmoid/(2*root))[:, None]
        return np.r_[factor, diagonal], np.vstack((factor_jac, diagonal_jac))

    def coupling(self, z):
        if self.mode == 'bilinear':
            return self.B0+np.einsum('imj,j->im', self.Bb, z), np.ones(1)
        with torch.no_grad():
            g = self.model.net.control_encode(torch.as_tensor(z[:2], dtype=torch.float64)).numpy()
        return self.B, g

    def reset(self) -> None:
        """Reset the residual estimator, fitted local operator and pending transition."""
        self.rhat = np.zeros(self.model.h)
        self._filtered_global_residual = np.zeros_like(self.rhat)
        self._filtered_regressor = np.zeros_like(self.rhat)
        self._pending_transition: tuple[np.ndarray, np.ndarray] | None = None
        self.last_rollout: RolloutMoments | None = None
        if self.local is not None:
            self.local.reset()

    def _preview(self, z: np.ndarray, zr: np.ndarray, next_reference: np.ndarray,
                 A: np.ndarray, B: np.ndarray, Kx: np.ndarray, Kr: np.ndarray,
                 gain_scale: np.ndarray) -> RolloutMoments:
        """Roll out frozen Riccati gains on updated means using one-step reference preview."""
        from tsmc_koopman_kalman import rollout_moments

        assert self.refinement is not None
        initial = torch.from_numpy(z)
        kx = initial.new_tensor(Kx)
        kr = initial.new_tensor(Kr)
        residual = initial.new_tensor(self.rhat)
        current_ref, target_ref = initial.new_tensor(zr), initial.new_tensor(next_reference)
        inverse_coupling = np.linalg.pinv(B, rcond=1e-10)
        first_ff = initial.new_tensor(inverse_coupling @ (next_reference - A @ zr))
        hold_ff = initial.new_tensor(inverse_coupling @ (next_reference - A @ next_reference))
        g = initial.new_tensor(gain_scale)

        def policy(step: int, state: torch.Tensor) -> torch.Tensor:
            reference = current_ref if step == 0 else target_ref
            ff = first_ff if step == 0 else hold_ff
            return (kx @ (state - reference) + kr @ residual + ff) / g

        delta = None if self.local is None else initial.new_tensor(self.local.delta)
        return rollout_moments(initial, self.horizon, policy,
                               lambda state, u: self.model.mean(state, u, self.mode),
                               self.model.covariance_factors, self.refinement, residual, delta)

    def action(self, x, reference, next_reference):
        start = time.perf_counter()
        z, zr, zr_next = self.lift(x), self.lift(reference), self.lift(next_reference)
        B, g = self.coupling(z)
        A = self.A if self.local is None else self.A + self.local.delta
        qeff = self.Q.copy()
        # U_ref=0 is fixed across all methods; constant Sigma has zero derivative.
        if self.uncertainty and not self.constant:
            if self.static_sensitivity is None:
                _, J = self.covariance_features(z, np.zeros(1))
                sensitivity = J.T@J
            else:
                sensitivity = self.static_sensitivity
            qeff += self.uncertainty*sensitivity  # 1/2 of Gauss-Newton Hessian
        R = self.R/(g[:, None]*g[None, :])
        Kx, Kr = riccati_gains(A, B, qeff, R, self.Pf, self.horizon)
        feedforward = np.linalg.pinv(B, rcond=1e-10)@(zr_next-A@zr)
        effective = Kx@(z-zr)+Kr@self.rhat+feedforward
        if self.refinement is not None and self.refinement.rollout_mode == "koopman_kalman":
            self.last_rollout = self._preview(z, zr, zr_next, A, B, Kx, Kr, g)
            offsets = (self.last_rollout.mean[1:] - self.last_rollout.prior_mean).numpy()
            effective += affine_preview_gain(A, B, qeff, R, self.Pf, offsets)
        nominal = effective/g*self.limit
        applied = np.clip(nominal, -self.limit, self.limit)
        u = applied/self.limit
        predicted = A@z+B@(u*g)
        if self.local is not None:
            # Snapshot the GLOBAL prediction evaluated at the applied, projected input.
            self._pending_transition = (z.copy(), self.A @ z + B @ (u * g))
        return applied, predicted, dict(saturated=bool(np.any(np.abs(nominal)>self.limit)),
                                        q_delta_norm=float(np.linalg.norm(qeff-self.Q)),
                                        latency=time.perf_counter()-start,
                                        input_outside_training=bool(np.any(applied < 0) or np.any(applied > 1)))

    def compute_control(self, x: np.ndarray, reference: np.ndarray,
                        next_reference: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict]:
        """Return the projected physical action, predictor output and diagnostics."""
        return self.action(x, reference, next_reference)

    def update(self, next_x, predicted):
        observed = self.lift(next_x)
        if self.local is None:
            self.rhat = (1-self.alpha)*self.rhat+self.alpha*(observed-predicted)
            return
        if self._pending_transition is None:
            raise RuntimeError("Local adaptation needs an applied action before update")
        z, global_prediction = self._pending_transition
        global_residual = observed - global_prediction
        self.local.update(z, global_residual)
        self._pending_transition = None
        self._filtered_global_residual = (1-self.alpha)*self._filtered_global_residual + self.alpha*global_residual
        self._filtered_regressor = (1-self.alpha)*self._filtered_regressor + self.alpha*z
        # Rebase the filtered residual when the local operator changes.
        self.rhat = self._filtered_global_residual - self.local.delta @ self._filtered_regressor


def reference_trajectory(task, steps, dt=.02):
    t = dt*np.arange(steps+1)
    if task == 'regulation':
        return np.zeros((steps+1, 2))
    if task == 'tracking':
        return np.stack((.35*np.sin(.6*t), .35*.6*np.cos(.6*t)), -1)
    raise ValueError(task)


def scenarios(seed, trials, steps, sigma, task, mismatch):
    rng = np.random.default_rng(seed)
    initial = rng.uniform([-0.8, -.5], [.8, .5], (trials, 2))
    reference = reference_trajectory(task, steps)
    noise = rng.uniform(-np.sqrt(3), np.sqrt(3), (trials, steps, 2))*sigma*np.array([np.pi, 8.])
    return dict(initial=initial, reference=reference, noise=noise, sigma=sigma, mismatch=mismatch, task=task, seed=seed)


def plant_step(x, u, noise, mismatch):
    # Exact same Euler dynamics/noise convention as the representation data.
    # Booleans retain the original two plants; floats support a declared sweep.
    strength = float(mismatch)
    g, damping = 9.8+1.96*strength, 1.-.3*strength
    return x+.02*np.array([x[1], -g*np.sin(x[0])-damping*x[1]+np.cos(x[0])*float(u[0])])+noise


def simulate(controller, scenario, keep=False):
    trial_rows, trajectories = [], []
    reference, noise = scenario['reference'], scenario['noise']
    steps = noise.shape[1]
    for j, initial in enumerate(scenario['initial']):
        x = initial.copy(); controller.reset()
        states, controls, diagnostics = [x.copy()], [], []
        failed = False
        for k in range(steps):
            try:
                u, predicted, diagnostic = controller.action(x, reference[k], reference[k+1])
                next_x = plant_step(x, u, noise[j, k], scenario['mismatch'])
                if not np.isfinite(next_x).all() or np.any(np.abs(next_x)>[np.pi, 8.]):
                    failed = True
                controller.update(next_x, predicted)
                states.append(next_x.copy()); controls.append(u.copy()); diagnostics.append(diagnostic)
                x = next_x
                if failed:
                    break
            except (FloatingPointError, np.linalg.LinAlgError) as exc:
                failed = True
                diagnostics.append(dict(error=str(exc)))
                break
        states, controls = np.asarray(states), np.asarray(controls).reshape(-1, 1)
        count = len(controls)
        errors = states-reference[:len(states)]
        # Failed episodes receive a fixed declared missing-step penalty; no survivor-only ranking.
        observed_cost = np.sum(5*errors[:count, 0]**2+.1*errors[:count, 1]**2+.02*controls[:, 0]**2)
        cost = float((observed_cost+(steps-count)*100.)/steps)
        tail = errors[max(1, len(errors)//2):]
        valid = [d for d in diagnostics if 'latency' in d]
        row = dict(trial=j, failed=failed, completed_steps=count, cost=cost,
                   angle_rmse=float(np.sqrt(np.mean(errors[:, 0]**2))),
                   velocity_rmse=float(np.sqrt(np.mean(errors[:, 1]**2))),
                   tail_angle_mse=float(np.mean(tail[:, 0]**2)) if len(tail) else None,
                   control_energy=float(np.mean(controls**2)) if count else None,
                   saturation_rate=float(np.mean([d['saturated'] for d in valid])) if valid else None,
                   q_delta_norm=float(np.mean([d['q_delta_norm'] for d in valid])) if valid else None,
                   input_outside_covariance_calibration_interval=float(np.mean([d['input_outside_training'] for d in valid])) if valid else None,
                   state_outside_mean_fit_fraction=float(np.mean(np.any(np.abs(states)>[1.2, 2.], axis=1))),
                   latency_median_ms=float(np.median([d['latency'] for d in valid])*1000) if valid else None)
        trial_rows.append(row)
        if keep:
            trajectories.append(dict(states=states, controls=controls))
    numeric = ['cost', 'angle_rmse', 'velocity_rmse', 'tail_angle_mse', 'control_energy',
               'saturation_rate', 'q_delta_norm', 'input_outside_covariance_calibration_interval',
               'state_outside_mean_fit_fraction', 'latency_median_ms']
    summary = {key: float(np.mean([r[key] for r in trial_rows if r[key] is not None])) for key in numeric}
    summary['failure_rate'] = float(np.mean([r['failed'] for r in trial_rows]))
    return dict(summary=summary, trials=trial_rows), trajectories


def inspect(checkpoint):
    controller = Controller(checkpoint)
    model = controller.model
    rows = []
    for x in [np.array([0., 0.]), np.array([.5, 0.]), np.array([-.5, .2])]:
        z = controller.lift(x); B, _ = controller.coupling(z)
        exact_B = np.array([0., .02*np.cos(x[0])*8/8])
        _, jac = controller.covariance_features(z, np.zeros(1))
        rows.append(dict(x=x.tolist(), learned_B_physical_projection=B[:2, 0].tolist(),
                         true_B_normalized=exact_B.tolist(), mean_zero_input=model.mean(torch.from_numpy(z), torch.zeros(1, dtype=torch.float64), controller.mode)[:2].tolist(),
                         q_delta_norm_at_unit_weight=float(np.linalg.norm(jac.T@jac))))
    return dict(A_spectral_radius=float(np.max(np.abs(np.linalg.eigvals(controller.A)))), examples=rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--phase', choices=['inspect', 'pilot'], default='pilot')
    p.add_argument('--trials', type=int, default=6)
    p.add_argument('--steps', type=int, default=300)
    p.add_argument('--rollout-mode', choices=['open_loop', 'koopman_kalman'], default='open_loop')
    p.add_argument('--pseudo-observation-variance', type=float, default=.01)
    p.add_argument('--enable-local-adapt', action='store_true')
    p.add_argument('--local-window', type=int, default=32)
    p.add_argument('--local-ridge', type=float, default=.1)
    p.add_argument('--local-update-every', type=int, default=4)
    args = p.parse_args(); torch.set_num_threads(1)
    args.output.mkdir(parents=True, exist_ok=False)
    report = dict(checkpoint=str(args.checkpoint), checkpoint_sha256=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(), inspection=inspect(args.checkpoint))
    if args.phase == 'pilot':
        refinement = None
        if (args.rollout_mode, args.pseudo_observation_variance, args.enable_local_adapt,
                args.local_window, args.local_ridge, args.local_update_every) != ("open_loop", .01, False, 32, .1, 4):
            from tsmc_koopman_kalman import RefinementConfig

            refinement = RefinementConfig(
                rollout_mode=args.rollout_mode,
                pseudo_observation_variance=args.pseudo_observation_variance,
                enable_local_adapt=args.enable_local_adapt,
                local_window=args.local_window,
                local_ridge=args.local_ridge,
                local_update_every=args.local_update_every,
            )
            report['refinement'] = asdict(refinement)
        rows = []
        for mismatch in (False, True):
            scenario = scenarios(120001+int(mismatch), args.trials, args.steps, .02, 'tracking', mismatch)
            for horizon in (20, 50):
                for weight in (0., 100., 1000., 10000.):
                    for alpha in (0., .05):
                        ctrl = Controller(args.checkpoint, horizon=horizon, uncertainty=weight, residual_alpha=alpha,
                                          refinement=refinement)
                        result, _ = simulate(ctrl, scenario)
                        row = dict(mismatch=mismatch, horizon=horizon, weight=weight, alpha=alpha, **result)
                        rows.append(row)
                        print(json.dumps({k: v for k, v in row.items() if k != 'trials'}), flush=True)
        report['pilot'] = rows
    (args.output/'report.json').write_text(json.dumps(report, indent=2, allow_nan=False))
    if args.phase == 'inspect':
        print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
