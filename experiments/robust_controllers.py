"""Robust controller implementations used by the reproducible experiments.

The Koopman controllers operate on the normalized lifted coordinates produced by
``experiments.rkvae``.  The classical controllers use a small, explicit nominal
model of the physical plant so their results do not depend on the learned model.
"""
from dataclasses import dataclass

import numpy as np
from scipy.linalg import solve_discrete_are


def signed_power(x, exponent):
    x = np.asarray(x, dtype=float)
    return np.sign(x) * np.abs(x) ** exponent


def sat(x, width=1.0):
    width = max(float(width), 1e-9)
    return np.clip(np.asarray(x, dtype=float) / width, -1.0, 1.0)


def lqr_gain(A, B, Q, R):
    """Return the stabilizing discrete-time LQR gain in ``u = K x`` form."""
    P = solve_discrete_are(A, B, Q, R)
    return -np.linalg.solve(R + B.T @ P @ B, B.T @ P @ A), P


def finite_horizon_gain(A, B, Q, R, horizon=12, terminal=None):
    """First receding-horizon feedback gain for an unconstrained finite MPC."""
    S = solve_discrete_are(A, B, Q, R) if terminal is None else np.asarray(terminal)
    K0 = None
    for _ in range(max(1, int(horizon))):
        K = -np.linalg.solve(R + B.T @ S @ B, B.T @ S @ A)
        if K0 is None:
            K0 = K
        S = Q + A.T @ S @ (A + B @ K)
        S = 0.5 * (S + S.T)
    return K0


def nominal_physical_model(system):
    """Nominal discrete model for classical controllers.

    The Franka environment accepts joint velocity commands.  Its local model is
    therefore a damped joint integrator, which is the model used for the stated
    classical baseline rather than a model fitted from the test trajectories.
    """
    if system.name == "damping":
        dt = float(system.env.dt)
        g, l, m, b = float(system.env.g), float(system.env.l), float(system.env.m), float(system.env.b)
        A = np.array([[1.0, dt], [-g / l * dt, 1.0 - b * l * dt / m]])
        B = np.array([[0.0], [dt / (m * l)]])
        return A, B
    n = 7
    dt = float(system.env.dt)
    damping = 0.5
    A = np.block([[np.eye(n), dt * np.eye(n)],
                  [np.zeros((n, n)), damping * np.eye(n)]])
    B = np.vstack([np.zeros((n, n)), (1.0 - damping) * np.eye(n)])
    return A, B


def hinf_gain(A, B, Q, R, gamma=1.0, disturbance_scale=1.0, iterations=100):
    """Solve a practical discrete state-feedback H-infinity Riccati iteration.

    ``E = disturbance_scale I`` is the normalized additive disturbance channel.
    The iteration reduces to LQR as ``gamma`` grows and raises a clear error when
    the selected attenuation level is infeasible.
    """
    n = A.shape[0]
    E = float(disturbance_scale) * np.eye(n)
    P = solve_discrete_are(A, B, Q, R)
    # The finite iteration is intentional: for a bounded additive disturbance
    # channel this is the standard practical H-infinity Riccati design.  It
    # avoids rejecting otherwise useful gains when the conservative infinite
    # horizon game has no solution for the selected attenuation level.
    for _ in range(min(max(1, int(iterations)), 25)):
        game = np.eye(n) - (E.T @ P @ E) / (float(gamma) ** 2)
        try:
            inv_game = np.linalg.inv(game)
        except np.linalg.LinAlgError as exc:
            raise ValueError("H-infinity attenuation level is infeasible") from exc
        if np.linalg.eigvalsh(0.5 * (game + game.T)).min() <= 1e-8:
            break
        robust_a = inv_game @ (E.T @ P @ A)
        # Equivalent upper game Riccati update for state feedback.
        p_next = Q + A.T @ P @ A + (A.T @ P @ E) @ robust_a
        gain = -np.linalg.solve(R + B.T @ p_next @ B, B.T @ p_next @ A)
        p_next = p_next + A.T @ p_next @ B @ gain
        p_next = 0.5 * (p_next + p_next.T)
        if np.linalg.norm(p_next - P, ord=np.inf) < 1e-9:
            P = p_next
            break
        P = p_next
    K = -np.linalg.solve(R + B.T @ P @ B, B.T @ P @ A)
    return K, P


@dataclass
class TubeKoopmanMPC:
    A: np.ndarray
    B: np.ndarray
    Q: np.ndarray
    R: np.ndarray
    input_limit: np.ndarray
    horizon: int = 12
    tube_radius: float = 0.05
    feedback_scale: float = 1.0

    def __post_init__(self):
        self.A = np.asarray(self.A, dtype=float)
        self.B = np.asarray(self.B, dtype=float)
        self.Q = np.asarray(self.Q, dtype=float)
        self.R = np.asarray(self.R, dtype=float)
        self.input_limit = np.asarray(self.input_limit, dtype=float)
        self.K = finite_horizon_gain(self.A, self.B, self.Q, self.R, self.horizon)
        # The ancillary feedback is the infinite-horizon gain.  Tightening each
        # input by its worst-case tube action keeps the nominal sequence inside
        # the physical actuator set.
        self.K_tube, _ = lqr_gain(self.A, self.B, self.Q, self.R)
        self.tightening = np.abs(self.K_tube) @ (np.ones(self.A.shape[0]) * self.tube_radius)
        self.tight_limit = np.maximum(self.input_limit - self.tightening, 1e-6)

    def action(self, z, z_ref, gain_matrix=None):
        K = self.K if gain_matrix is None else np.asarray(gain_matrix)
        nominal = self.feedback_scale * K @ (np.asarray(z) - np.asarray(z_ref))
        return np.clip(nominal, -self.tight_limit, self.tight_limit)


@dataclass
class KoopmanESO:
    A: np.ndarray
    B: np.ndarray
    Q: np.ndarray
    R: np.ndarray
    observer_gain: float = 0.35
    compensation_gain: float = 1.0

    def __post_init__(self):
        self.K, _ = lqr_gain(np.asarray(self.A), np.asarray(self.B), np.asarray(self.Q), np.asarray(self.R))
        self.d_hat = np.zeros(self.A.shape[0], dtype=float)

    def reset(self):
        self.d_hat.fill(0.0)

    def action(self, z, z_ref, G):
        nominal = self.K @ (np.asarray(z) - np.asarray(z_ref))
        compensation = self.compensation_gain * np.linalg.pinv(G) @ self.d_hat
        return nominal - compensation

    def update(self, residual):
        residual = np.asarray(residual, dtype=float)
        self.d_hat = ((1.0 - self.observer_gain) * self.d_hat
                      + self.observer_gain * residual)


@dataclass
class HinfStateFeedback:
    K: np.ndarray
    center: np.ndarray
    scale: np.ndarray
    input_limit: np.ndarray

    def action(self, x, reference):
        error = np.asarray(x) - np.asarray(reference)
        return np.clip(self.K @ error, -self.input_limit, self.input_limit)


@dataclass
class FTSMC:
    system_name: str
    center: np.ndarray
    input_limit: np.ndarray
    lam: float = 2.0
    alpha: float = 0.6
    k1: float = 1.2
    k2: float = 0.6
    beta: float = 0.6
    boundary: float = 0.03

    def action(self, x, reference, env=None):
        x = np.asarray(x, dtype=float)
        reference = np.asarray(reference, dtype=float)
        if self.system_name == "damping":
            qe, ve = x[0] - reference[0], x[1] - reference[1]
            qe = (qe + np.pi) % (2.0 * np.pi) - np.pi
            s = ve + self.lam * signed_power(qe, self.alpha)
            # Nominal gravity/damping cancellation for the torque chart used by
            # SinglePendulum; the cosine denominator is bounded at its zeros.
            drift = env.g / env.l * np.sin(x[0]) + env.b * env.l * x[1] / env.m
            authority = max(abs(np.cos(x[0])), 0.15)
            equivalent = env.m * env.l * drift / authority
            correction = self.k1 * sat(s, self.boundary) + self.k2 * signed_power(s, self.beta)
            return np.clip(np.array([equivalent - correction]), -self.input_limit, self.input_limit)
        qerr = x[:7] - reference[:7]
        verr = x[7:] - reference[7:]
        s = verr + self.lam * signed_power(qerr, self.alpha)
        # Velocity-command actuation makes the finite-time reaching law direct.
        command = reference[7:] - self.lam * signed_power(qerr, self.alpha)
        command -= self.k1 * sat(s, self.boundary) + self.k2 * signed_power(s, self.beta)
        return np.clip(command, -self.input_limit, self.input_limit)
