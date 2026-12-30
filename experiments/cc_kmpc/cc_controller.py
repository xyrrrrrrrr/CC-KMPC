"""Soft directional chance constraints on a frozen Koopman predictor."""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

import clarabel
import numpy as np
from scipy import sparse
import torch


def condense(A: np.ndarray, bias: np.ndarray, horizon: int) -> tuple[np.ndarray, np.ndarray]:
    """Map the initial lifted state and affine bias onto z_1 through z_H."""
    powers = np.stack([np.linalg.matrix_power(A, i) for i in range(horizon + 1)])
    return powers[1:], np.cumsum(powers[:-1] @ bias, axis=0)


def input_map(A: np.ndarray, coupling: np.ndarray) -> np.ndarray:
    """Map the time-major effective input vector onto the lifted state stack."""
    horizon, h, m = coupling.shape
    result = np.zeros((horizon, h, horizon*m))
    result[0, :, :m] = coupling[0]
    for i in range(1, horizon):
        result[i, :, :i*m] = A @ result[i-1, :, :i*m]
        result[i, :, i*m:(i+1)*m] = coupling[i]
    return result


def directional_margin(gamma_x: np.ndarray, covariance: np.ndarray, kappa: float) -> np.ndarray:
    variance = np.einsum("ri,tij,rj->tr", gamma_x, covariance, gamma_x, optimize=False)
    return kappa * np.sqrt(np.maximum(variance, 0.))


def propagate(jacobian: np.ndarray, process: np.ndarray) -> np.ndarray:
    """Starting from known z_0, propagate symmetric horizon covariances."""
    covariances = np.empty_like(process)
    previous = np.zeros_like(process[0])
    for i, (matrix, noise) in enumerate(zip(jacobian, process)):
        predicted = matrix @ previous @ matrix.T + noise
        previous = covariances[i] = .5 * (predicted + predicted.T)
    return covariances


def covariance_at(model, head, states, inputs, next_states, shift=None):
    if isinstance(head, torch.Tensor):
        return head.numpy()[None].repeat(len(states), axis=0)
    return head.assemble(*head.components(model, states, inputs, next_states, shift)).numpy()


@dataclass(frozen=True)
class QPSolution:
    effective: np.ndarray
    slack: np.ndarray
    status: str
    iterations: int
    update_ms: float
    solve_ms: float


class SoftStateQP:
    """Persistent direct Clarabel workspace for a box and soft inequalities."""

    def __init__(self, input_dim: int, rows: int, *, fixed_g: np.ndarray | None = None,
                 fixed_hessian: np.ndarray | None = None, rho1: float = 1e4, rho2: float = 1e5):
        self.nu, self.nr = input_dim, rows
        self.fixed_g = fixed_g
        self.fixed_hessian = fixed_hessian
        self.slack_scale = 100.
        columns, rows_index = np.tril_indices(input_dim)
        self.p_rows, self.p_cols = rows_index, columns
        self.diagonal_mask = self.p_rows == self.p_cols
        p_values = np.r_[np.zeros(len(self.p_rows)), np.full(rows, 2*rho2/self.slack_scale**2)]
        variables = input_dim + rows
        p_indptr = np.r_[0, np.cumsum(np.r_[np.arange(1, input_dim+1), np.ones(rows, dtype=int)])]
        self.P = sparse.csc_matrix((p_values, np.r_[self.p_rows, np.arange(input_dim, variables)], p_indptr),
                                   shape=(variables, variables))
        # Column layout is [G rows, upper box, lower box] for inputs and
        # [state inequality, nonnegative slack] for the scaled slacks.
        a_rows = np.concatenate([
            np.column_stack((np.tile(np.arange(rows), (input_dim, 1)),
                             rows+np.arange(input_dim), rows+input_dim+np.arange(input_dim))).ravel(),
            np.column_stack((np.arange(rows), rows+2*input_dim+np.arange(rows))).ravel(),
        ])
        g = np.zeros((rows, input_dim)) if fixed_g is None else fixed_g
        a_dat = np.concatenate([
            np.column_stack((g.T, np.ones(input_dim), -np.ones(input_dim))).ravel(),
            np.tile([-1./self.slack_scale, -1.], rows),
        ])
        self.a_mask = slice(0, input_dim*(rows+2))
        a_indptr = np.r_[0, np.cumsum(np.r_[np.full(input_dim, rows+2, dtype=int), np.full(rows, 2)])]
        self.A = sparse.csc_matrix((a_dat, a_rows, a_indptr), shape=(2*variables, variables))
        self.q = np.r_[np.zeros(input_dim), np.full(rows, rho1/self.slack_scale)]
        self.rhs = np.zeros(2*variables)
        self.settings = clarabel.DefaultSettings()
        self.settings.verbose = False
        self.settings.max_iter = 80
        self.settings.max_threads = 1
        self.settings.presolve_enable = False
        self.settings.chordal_decomposition_enable = False
        self.settings.input_sparse_dropzeros = False
        self.settings.tol_gap_rel = self.settings.tol_gap_abs = self.settings.tol_feas = 1e-9
        self.solver = None
        if fixed_hessian is not None:
            self.fixed_upper = 2.*fixed_hessian[self.p_rows, self.p_cols]
        self.cones = [clarabel.NonnegativeConeT(len(self.rhs))]

    def solve(self, linear: np.ndarray, cost_diagonal: np.ndarray, low: np.ndarray, high: np.ndarray,
              wall: np.ndarray, *, g: np.ndarray | None = None, hessian: np.ndarray | None = None) -> QPSolution:
        start = perf_counter()
        nu, nr = self.nu, self.nr
        active_p = self.P.data[:len(self.p_rows)]
        active_p[:] = self.fixed_upper if self.fixed_hessian is not None else 2.*hessian[self.p_rows, self.p_cols]
        active_p[self.diagonal_mask] += 2.*cost_diagonal
        self.q[:nu] = linear
        self.rhs[:nr] = wall
        self.rhs[nr:nr+nu] = high
        self.rhs[nr+nu:nr+2*nu] = -low
        if self.fixed_g is None:
            self.A.data[self.a_mask].reshape(nu, nr+2)[:, :nr] = g.T
        if self.solver is None:
            self.solver = clarabel.DefaultSolver(self.P, self.q, self.A, self.rhs, self.cones, self.settings)
        elif self.fixed_g is None:
            self.solver.update(P=self.P, A=self.A, q=self.q, b=self.rhs)
        else:
            self.solver.update(P=self.P, q=self.q, b=self.rhs)
        ready = perf_counter()
        solution = self.solver.solve()
        ended = perf_counter()
        status = str(solution.status)
        point = np.asarray(solution.x)
        if status not in ("Solved", "AlmostSolved") or not np.isfinite(point).all():
            raise RuntimeError(f"Clarabel {status}, primal residual {solution.r_prim:.3g}, dual residual {solution.r_dual:.3g}")
        if solution.r_prim > 1e-7 or solution.r_dual > 1e-7:
            raise RuntimeError(f"Inaccurate Clarabel result {status}, r_prim={solution.r_prim:.3g}, r_dual={solution.r_dual:.3g}")
        xi = np.clip(point[:nu], low, high)
        wall_matrix = self.fixed_g if self.fixed_g is not None else g
        exact_slack = np.maximum(wall_matrix @ xi - wall, 0.)
        slack = np.maximum(exact_slack, point[nu:]/self.slack_scale)
        return QPSolution(xi, slack, status, solution.iterations, (ready-start)*1000, (ended-ready)*1000)


class ChanceConstrainedKMPC:
    """Horizon-five MPC with frozen couplings and a lifted ancillary feedback."""

    def __init__(self, model, head, Q: np.ndarray, R: np.ndarray, Pf: np.ndarray,
                 ancillary: np.ndarray, Gamma: np.ndarray, gamma: np.ndarray,
                 *, horizon: int = 5, kappa: float = 1.6449, physical_shift: float = 0.,
                 rho1: float = 1e4, rho2: float = 1e5):
        self.model, self.head = model, head
        self.n, self.m, self.h, self.H = model.n, model.m, model.h, horizon
        self.Gamma, self.gamma = np.asarray(Gamma), np.asarray(gamma)
        self.R_diag = np.diag(R).copy()
        if not np.array_equal(R, np.diag(self.R_diag)):
            raise ValueError("Expected the verified diagonal input weight")
        self.K_anc = np.asarray(ancillary)
        self.A = model.transition.weight.detach().numpy()
        b = model.transition.bias
        self.bias = b.detach().numpy() if b is not None else np.zeros(self.h)
        self.Mx, self.offset = condense(self.A, self.bias, horizon)
        self.QH = np.stack([Q]*(horizon-1) + [Pf])
        self.lifted = model.mode == "control-lifted"
        self.kappa = float(kappa)
        self.shift = physical_shift*np.eye(self.n) if physical_shift else None
        if physical_shift and isinstance(head, torch.Tensor):
            raise ValueError("The OOD physical-block shift is defined for JacBlock")
        self.cached = None
        if self.lifted:
            B = model.B.detach().numpy()
            self.cached = self.blocks(input_map(self.A, np.broadcast_to(B, (horizon, self.h, self.m))))
        fixed_hessian, fixed_g = (self.cached[1], self.cached[2]) if self.lifted else (None, None)
        self.qp = SoftStateQP(horizon*self.m, horizon*len(self.gamma), fixed_g=fixed_g,
                              fixed_hessian=fixed_hessian, rho1=rho1, rho2=rho2)
        self.reset()

    def reset(self):
        self.u_warm = np.zeros((self.H, self.m))
        self.diag = {}

    def blocks(self, full_map: np.ndarray):
        physical = full_map[:, :self.n]
        weighted = (self.QH @ physical).reshape(self.H*self.n, -1)
        hessian = physical.reshape(self.H*self.n, -1).T @ weighted
        walls = (self.Gamma @ physical).reshape(self.H*len(self.gamma), -1)
        return weighted, hessian, walls, full_map

    def tighten(self, prior, following, warm, coupling, gate):
        process = covariance_at(self.model, self.head, prior, warm, following, self.shift)
        open_jacobian = self.model.predictor_state_jacobian(prior, warm, gate).numpy()
        jacobian = open_jacobian + coupling @ self.K_anc
        physical = propagate(jacobian, process)[:, :self.n, :self.n]
        return directional_margin(self.Gamma, physical, self.kappa), physical

    @torch.no_grad()
    def compute_control(self, x: np.ndarray, references: np.ndarray) -> np.ndarray:
        start = perf_counter()
        state = self.model.lift(torch.from_numpy(x))
        states = [state]
        warm = torch.from_numpy(self.u_warm)
        for u in warm:
            states.append(self.model(states[-1], u))
        states = torch.stack(states)
        prior, following = states[:-1], states[1:]
        gate = self.model.gain_derivatives(prior[:, :self.n]) if self.lifted and self.kappa else None
        if gate is not None:
            gains = gate[0].numpy()
        elif self.lifted:
            gains = self.model.gain(prior[:, :self.n]).numpy()
        else:
            gains = np.ones_like(self.u_warm)
        coupling = self.model.coupling(prior).numpy()
        if self.kappa:
            backoff, covariance = self.tighten(prior, following, warm, coupling, gate)
        else:
            backoff, covariance = np.zeros((self.H, len(self.gamma))), None
        after_rollout = perf_counter()
        weighted, hessian, walls, full_map = self.cached if self.lifted else self.blocks(input_map(self.A, coupling))
        base = (self.Mx @ state.numpy() + self.offset)[:, :self.n]
        gradient = 2.*((base-references[1:]).ravel() @ weighted)
        rhs = (self.gamma - backoff - base @ self.Gamma.T).ravel()
        g_flat = gains.ravel()
        input_weight = (self.R_diag/gains**2).ravel()
        before_qp = perf_counter()
        solution = self.qp.solve(gradient, input_weight, -g_flat, g_flat, rhs,
                                 g=walls, hessian=hessian)
        effective = solution.effective.reshape(self.H, self.m)
        planned = np.clip(effective/gains, -1., 1.)
        self.u_warm = np.concatenate((planned[1:], planned[-1:]))
        self.diag = dict(
            slack=solution.slack.reshape(self.H, -1), status=solution.status, iterations=solution.iterations,
            backoff=backoff, covariance=covariance, mean_1=base[0] + full_map[0,:self.n] @ solution.effective,
        )
        finish = perf_counter()
        self.diag["timing_ms"] = ((after_rollout-start)*1000,
                                  (before_qp-after_rollout)*1000+solution.update_ms,
                                  solution.solve_ms, (finish-start)*1000)
        return planned[0]


class OneStepSafetyFilter:
    """Filter the verified LQT action with a one-step chance-constrained QP."""

    def __init__(self, nominal, model, head, Gamma: np.ndarray, gamma: np.ndarray, R: np.ndarray,
                 *, kappa: float = 1.6449):
        self.nominal, self.model, self.head = nominal, model, head
        self.Gamma, self.gamma, self.R_diag = Gamma, gamma, np.diag(R)
        self.n, self.m, self.kappa = model.n, model.m, kappa
        self.lifted = model.mode == "control-lifted"
        G = Gamma @ model.B.detach().numpy()[:self.n] if self.lifted else None
        self.qp = SoftStateQP(self.m, len(gamma), fixed_g=G, fixed_hessian=np.zeros((self.m,self.m)))
        self.reset()

    def reset(self):
        self.nominal.reset()
        self.diag = {}

    @torch.no_grad()
    def compute_control(self, x: np.ndarray, references: np.ndarray) -> np.ndarray:
        start = perf_counter()
        nominal = self.nominal.compute_control(x, references)
        nom_rollout, _, nom_total = self.nominal.diag["timing"]
        after_nominal = perf_counter()
        state = self.model.lift(torch.from_numpy(x))
        proposed = torch.from_numpy(nominal)
        following = self.model(state, proposed)
        covariance = covariance_at(self.model, self.head, state[None], proposed[None], following[None])[:, :self.n, :self.n]
        margin = directional_margin(self.Gamma, covariance, self.kappa)
        g = self.model.gain(torch.from_numpy(x)).numpy() if self.lifted else np.ones(self.m)
        B = self.model.coupling(state).numpy()[:self.n]
        base = self.model.transition(state).numpy()[:self.n]
        after_rollout = perf_counter()
        cost = self.R_diag/g**2
        gradient = -2.*cost*(nominal*g)
        wall = self.gamma - margin[0] - self.Gamma @ base
        wall_matrix = self.Gamma @ B
        before_qp = perf_counter()
        solution = self.qp.solve(gradient, cost, -g, g, wall, g=wall_matrix)
        u = np.clip(solution.effective/g, -1., 1.)
        self.diag = dict(
            slack=solution.slack[None], status=solution.status, iterations=solution.iterations,
            backoff=margin, covariance=covariance, mean_1=base + B @ solution.effective,
            nominal_ms=nom_total,
        )
        finish = perf_counter()
        self.diag["timing_ms"] = (nom_rollout+(after_rollout-after_nominal)*1000,
                                  (before_qp-after_rollout)*1000+solution.update_ms,
                                  solution.solve_ms, (finish-start)*1000)
        return u

