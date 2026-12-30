"""Route 1 torque and background disturbances for the inverted pendulum."""

from __future__ import annotations

import numpy as np
from scipy.special import expit

from experiments.rep_verification.data import coordinate_maps, pendulum_step


TRAIN_BACKGROUND_STD = 0.001
OOD_BACKGROUND_STD = 0.005
_, STATE_SCALE, INPUT_SCALE = coordinate_maps("pendulum")
DT = 0.02
# Physical torque coefficient of the repository's semi-implicit Euler step.
TORQUE_RESPONSE = (3.0 * DT) * np.array([DT, 1.0]) / STATE_SCALE


def torque_std(x: np.ndarray, u: np.ndarray) -> np.ndarray:
    """Return the physical torque standard deviation at normalized (x, u)."""
    theta = x[..., 0] * STATE_SCALE[0]
    torque = u[..., 0] * INPUT_SCALE[0]
    return 0.05 + 0.20 * np.abs(torque) + 2.0 * expit(12.0 * (theta - 0.10))


def step(
    x: np.ndarray,
    u: np.ndarray,
    torque_normal: np.ndarray | float,
    background_normal: np.ndarray,
    background_std: float = TRAIN_BACKGROUND_STD,
) -> np.ndarray:
    """Apply explicit standard-normal draws to one or more plant transitions.

    Pass the applied normalized command in u with shape (..., 1). The
    independent torque and background draws have shapes (...) and (..., 2).
    Holding draws fixed supports paired comparisons between controllers.
    """
    torque_noise = torque_std(x, u) * torque_normal
    # The plant is affine in torque. This is exactly the effect of injecting
    # torque noise before the velocity update and then advancing the angle.
    return (
        pendulum_step(x, u)
        + torque_noise[..., None] * TORQUE_RESPONSE
        + background_std * background_normal
    )


def conditional_covariance(
    x: np.ndarray, u: np.ndarray, background_std: float = TRAIN_BACKGROUND_STD
) -> np.ndarray:
    """Return the exact one-step conditional physical-block covariance in normalized coordinates."""
    torque_variance = torque_std(x, u) ** 2
    return (
        torque_variance[..., None, None] * np.outer(TORQUE_RESPONSE, TORQUE_RESPONSE)
        + background_std**2 * np.eye(2)
    )
