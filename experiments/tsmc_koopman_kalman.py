"""Optional online Koopman correction and Kalman moment propagation."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Callable, Literal
import math

import numpy as np
import torch
from torch import Tensor


@dataclass(frozen=True)
class RefinementConfig:
    rollout_mode: Literal["open_loop", "koopman_kalman"] = "open_loop"
    pseudo_observation_variance: float = 0.01
    enable_local_adapt: bool = False
    local_window: int = 32
    local_ridge: float = 0.1
    local_update_every: int = 4

    def __post_init__(self) -> None:
        if self.rollout_mode not in ("open_loop", "koopman_kalman"):
            raise ValueError("Unknown rollout mode")
        if self.local_window < 2 or self.local_update_every < 1:
            raise ValueError("Local window must be at least two and cadence positive")
        for value in (self.local_ridge, self.pseudo_observation_variance):
            if not math.isfinite(value) or value <= 0:
                raise ValueError("Ridge and pseudo-observation variance must be finite and positive")


class LocalOperator:
    """Fit a state-only correction to centered global transition residuals."""

    def __init__(self, dimension: int, config: RefinementConfig) -> None:
        self.dimension = dimension
        self.config = config
        self.reset()

    def reset(self) -> None:
        self.history: deque[tuple[np.ndarray, np.ndarray]] = deque(maxlen=self.config.local_window)
        self.delta = np.zeros((self.dimension, self.dimension))
        self.count = 0

    def update(self, z: np.ndarray, global_residual: np.ndarray) -> None:
        """Append one completed transition and refit at the configured cadence."""
        self.history.append((z.copy(), global_residual.copy()))
        self.count += 1
        if len(self.history) < 2 or self.count % self.config.local_update_every:
            return
        states, residuals = map(np.stack, zip(*self.history))
        states -= states.mean(axis=0)
        residuals -= residuals.mean(axis=0)
        gram = states.T @ states + self.config.local_ridge * np.eye(self.dimension)
        self.delta = np.linalg.solve(gram, states.T @ residuals).T


@dataclass(frozen=True)
class RolloutMoments:
    mean: Tensor            # (H + 1, h), including measured initial state
    covariance: Tensor      # (H + 1, h, h)
    prior_mean: Tensor      # (H, h), before using pseudo-observations
    prior_covariance: Tensor  # (H, h, h), before using pseudo-observations
    controls: Tensor        # (H, m), normalized and projected


def symmetric(matrix: Tensor) -> Tensor:
    return (matrix + matrix.mT) * 0.5


def joseph_update(mean: Tensor, prior: Tensor, observation: Tensor,
                  variance: float) -> tuple[Tensor, Tensor]:
    """Identity observation map with independent isotropic assumed error."""
    identity = torch.eye(mean.numel(), dtype=mean.dtype, device=mean.device)
    innovation_factor = torch.linalg.cholesky(symmetric(prior) + variance * identity)
    gain = torch.cholesky_solve(prior.mT, innovation_factor).mT
    remainder = identity - gain
    covariance = remainder @ prior @ remainder.mT + variance * (gain @ gain.mT)
    # Scale the diagonal safeguard to the posterior's floating-point precision.
    jitter = torch.finfo(mean.dtype).eps * covariance.diagonal().abs().amax().clamp_min(1)
    return mean + gain @ (observation - mean), symmetric(covariance) + jitter * identity


ControlPolicy = Callable[[int, Tensor], Tensor]
Transition = Callable[[Tensor, Tensor], Tensor]
NoiseFactors = Callable[[Tensor, Tensor], tuple[Tensor, Tensor]]


def rollout_moments(
    initial: Tensor,
    horizon: int,
    policy: ControlPolicy,
    transition: Transition,
    noise_factors: NoiseFactors,
    config: RefinementConfig,
    residual: Tensor | None = None,
    delta: Tensor | None = None,
) -> RolloutMoments:
    """Propagate one trajectory. Policy returns the normalized command before clipping.

    The global branch uses the same applied inputs as the refined branch. Its
    output is a model reference, so conditioning here is a forecasting heuristic.
    The current residual estimate and local operator are held fixed over the preview.
    """
    if initial.ndim != 1 or horizon < 1:
        raise ValueError("Expected a single lifted state and a positive horizon")
    h = initial.numel()
    mean = reference = initial.detach()
    covariance = initial.new_zeros(h, h)
    residual = torch.zeros_like(mean) if residual is None else residual
    delta = torch.zeros_like(covariance) if delta is None else delta
    means, covariances = [mean], [covariance]
    prior_means, prior_covariances, controls = [], [], []
    for step in range(horizon):
        def command(state: Tensor) -> Tensor:
            return policy(step, state).clamp(-1, 1)

        def predict(state: Tensor) -> Tensor:
            return transition(state, command(state)) + delta @ state + residual

        # Include feedback and saturation in the local closed-loop Jacobian.
        jacobian = torch.autograd.functional.jacobian(predict, mean, vectorize=True)
        with torch.no_grad():
            u = command(mean)
            factor, diagonal = noise_factors(mean, u)
            prior = symmetric(jacobian @ covariance @ jacobian.mT
                              + factor @ factor.mT + torch.diag(diagonal))
            predicted = transition(mean, u) + delta @ mean + residual
            if config.rollout_mode == "koopman_kalman":
                reference = transition(reference, u)
                mean, covariance = joseph_update(
                    predicted, prior, reference, config.pseudo_observation_variance)
            else:
                mean, covariance = predicted, prior
            means.append(mean)
            covariances.append(covariance)
            prior_means.append(predicted)
            prior_covariances.append(prior)
            controls.append(u)
    return RolloutMoments(torch.stack(means), torch.stack(covariances),
                          torch.stack(prior_means), torch.stack(prior_covariances),
                          torch.stack(controls))
