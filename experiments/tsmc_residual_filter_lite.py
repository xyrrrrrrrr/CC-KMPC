"""Small covariance-aware residual filter; no new network or training stage.

Initialize with the mean process covariance from TRAINING data. At decision k,
use .mean for compensation. Only after observing z[k+1], call update with
z[k+1] - M(z[k], applied_u[k]) and the saved covariance at that applied input.
Local residual persistence is a working approximation, not a plant assumption.
"""
import numpy as np


class ResidualFilter:
    def __init__(self, training_covariance, drift_ratio=1e-4):
        covariance = np.asarray(training_covariance, dtype=float)
        if covariance.ndim != 2 or covariance.shape[0] != covariance.shape[1]:
            raise ValueError('Expected a square training covariance')
        if not np.isfinite(covariance).all() or not np.isfinite(drift_ratio) or drift_ratio < 0:
            raise ValueError('Covariance and nonnegative drift ratio must be finite')
        self.initial_covariance = np.diag(np.diag(covariance))
        np.linalg.cholesky(self.initial_covariance)
        self.drift = drift_ratio * self.initial_covariance
        self.identity = np.eye(len(covariance))
        self.reset()

    def reset(self):
        self.mean = np.zeros(len(self.identity))
        self.covariance = self.initial_covariance.copy()

    def update(self, observed_residual, process_covariance):
        """Return the residual estimate available for the NEXT control action."""
        d = np.asarray(observed_residual, dtype=float)
        noise = np.asarray(process_covariance, dtype=float)
        if d.shape != self.mean.shape or noise.shape != self.covariance.shape:
            raise ValueError('Residual/covariance dimensions do not match')
        if not np.isfinite(d).all() or not np.isfinite(noise).all():
            raise ValueError('Nonfinite observation')
        noise = .5 * (noise + noise.T)
        np.linalg.cholesky(noise)  # The existing head supplies a positive floor.
        prior = self.covariance
        gain = np.linalg.solve((prior + noise).T, prior.T).T
        self.mean = self.mean + gain @ (d - self.mean)
        left = self.identity - gain
        posterior = left @ prior @ left.T + gain @ noise @ gain.T
        self.covariance = .5 * (posterior + posterior.T) + self.drift
        return self.mean.copy()
