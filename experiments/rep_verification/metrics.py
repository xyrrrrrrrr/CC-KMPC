"""Metrics shared by the representation and open-loop diagnostics."""

import math

import numpy as np
import torch
from scipy.stats import chi2


@torch.no_grad()
def rollout_mean(model, x0, actions):
    state = model.lift(x0)
    states = [state]
    for action in actions.unbind(dim=1):
        state = model(state, action)
        states.append(state)
    return torch.stack(states, dim=1)


def forecast_mse(predicted, targets):
    """Mean squared error over the examples and coordinates, per horizon."""
    return (predicted - targets).square().mean(dim=(0, 2))


def sample_covariance(x):
    centered = x - x.mean(dim=-2, keepdim=True)
    return centered.transpose(-2, -1) @ centered / (x.shape[-2] - 1)


def effective_rank(features):
    eigenvalues = torch.linalg.eigvalsh(sample_covariance(features.double())).clamp_min(0.)
    power = eigenvalues.sum()
    if power == 0:
        return 0.0
    probabilities = eigenvalues / power
    active = probabilities[probabilities > 1e-12]
    return float((-torch.sum(active * active.log())).exp())


@torch.no_grad()
def noise_amplification(model, states, draws=20, sigma=.005, seed=2026120307):
    """Energy ratio using the same pseudorandom inputs for every checkpoint."""
    rng = torch.Generator(device=states.device).manual_seed(seed)
    energy, noise_energy = torch.zeros(2, dtype=torch.float64, device=states.device)
    for x in states.split(2048):
        noise = torch.randn((len(x), draws, x.shape[-1]), generator=rng, device=x.device, dtype=x.dtype) * sigma
        change = model.encode(x[:, None] + noise)[0] - model.encode(x)[0][:, None]
        energy += change.square().sum(dtype=torch.float64)
        noise_energy += noise.square().sum(dtype=torch.float64)
    return float(energy / noise_energy)


def pearson_blocks(ex, error):
    """Columns with no empirical variance contribute zero and are counted."""
    a = ex.reshape(-1, ex.shape[-1]).double()
    b = error.reshape(-1, error.shape[-1]).double()
    a, b = a - a.mean(0), b - b.mean(0)
    denominator = a.norm(dim=0)[:, None] * b.norm(dim=0)[None]
    active = denominator > 0.
    safe = torch.where(active, denominator, torch.ones_like(denominator))
    block = torch.where(active, a.T @ b / safe, torch.zeros_like(denominator))
    return float(block.abs().mean()), float(block.abs().max()), int((~active).sum())


def sqrt_psd(matrix):
    symmetric = (matrix + matrix.transpose(-1, -2)) * .5
    eigenvalues, eigenvectors = torch.linalg.eigh(symmetric)
    return (eigenvectors * eigenvalues.clamp_min(0.).sqrt().unsqueeze(-2)) @ eigenvectors.transpose(-1, -2)


def wasserstein(mean1, cov1, mean2, cov2):
    sqrt1 = sqrt_psd(cov1)
    distance = (mean1 - mean2).square().sum(-1)
    covariance = cov1 + cov2 - 2 * sqrt_psd(sqrt1 @ cov2 @ sqrt1)
    return (distance + covariance.diagonal(dim1=-2, dim2=-1).sum(-1)).clamp_min(0.).sqrt()


def normal_scores(error, covariance):
    """Per-vector Gaussian NLL and squared Mahalanobis distance."""
    chol = torch.linalg.cholesky(covariance)
    whitened = torch.linalg.solve_triangular(chol, error.unsqueeze(-1), upper=False)
    m2 = whitened.square().sum((-1, -2))
    logdet = 2 * chol.diagonal(dim1=-2, dim2=-1).log().sum(-1)
    return .5 * (m2 + logdet + error.shape[-1] * math.log(2 * math.pi)), m2


def predictive_scores(samples, mean, covariance):
    """Score physical samples [anchors, repeats, n] for Gaussian forecasts."""
    n = mean.shape[-1]
    error = samples - mean[:, None]
    chol = torch.linalg.cholesky(covariance)
    whitened = torch.linalg.solve_triangular(chol, error.transpose(1, 2), upper=False)
    m2 = whitened.square().sum(1)
    logdet = 2 * chol.diagonal(dim1=-2, dim2=-1).log().sum(-1)
    nll = .5 * (m2 + logdet[:, None] + n * math.log(2 * math.pi))
    standardized = error.abs() / covariance.diagonal(dim1=-2, dim2=-1).sqrt()[:, None]
    observed_cov = sample_covariance(samples)
    obs_mean = samples.mean(1)
    result = dict(nll=float(nll.mean()), nmse=float(m2.mean() / n),
                  w2=float(wasserstein(mean, covariance, obs_mean, observed_cov).mean()),
                  mean_mse=float((mean - obs_mean).square().mean()),
                  logdet_per_dim=float(logdet.mean() / n),
                  trace=float(covariance.diagonal(dim1=-2, dim2=-1).sum(-1).mean()),
                  mc_trace=float(observed_cov.diagonal(dim1=-2, dim2=-1).sum(-1).mean()))
    for p, z in ((68, 1.), (90, 1.6449), (95, 1.96)):
        result[f"ell_{p}"] = float((m2 <= chi2.ppf(p / 100, n)).double().mean())
        result[f"marg_{p}"] = float((standardized <= z).double().mean())
    return result


def matrix_alignment(predicted, target):
    p = predicted.flatten(-2)
    t = target.flatten(-2)
    norm = t.norm(dim=-1)
    cosine = (p * t).sum(-1) / (norm * p.norm(dim=-1))
    relative = (p - t).norm(dim=-1) / norm
    return float(cosine.mean()), float(relative.mean())


def parameters(module):
    return sum(p.numel() for p in module.parameters() if p.requires_grad)


def summary(values):
    x = np.asarray(values, dtype=float)
    return dict(mean=float(x.mean()), std=float(x.std(ddof=1)) if len(x) > 1 else 0., n=len(x))
