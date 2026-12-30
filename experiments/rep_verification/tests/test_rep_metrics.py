"""Analytic reference checks for the representation diagnostic metrics."""

import math

import numpy as np
import pytest
import torch

from data import pendulum_step
from metrics import (effective_rank, forecast_mse, matrix_alignment, noise_amplification,
                     normal_scores, pearson_blocks, predictive_scores, sample_covariance,
                     wasserstein)
from model import JacobianBlockCovHead, ProbKoopmanStage1
from moment_audit import propagate


def test_prediction_mse():
    prediction = torch.tensor([[[1., 2.], [3., 4.]], [[2., 1.], [4., 3.]]])
    torch.testing.assert_close(forecast_mse(prediction, torch.zeros_like(prediction)),
                               torch.tensor([2.5, 12.5]))


def test_effective_rank_and_covariance():
    features = torch.tensor([[1., 1., 0.], [-1., 1., 0.], [1., -1., 0.], [-1., -1., 0.]],
                            dtype=torch.float64)
    expected = torch.diag(torch.tensor([4/3, 4/3, 0.], dtype=features.dtype))
    torch.testing.assert_close(sample_covariance(features), expected)
    assert effective_rank(features) == pytest.approx(2.)
    assert effective_rank(features[:, :1]) == pytest.approx(1.)
    assert effective_rank(features * 0.) == 0.


def test_noise_amplification_exact_linear_map():
    class Encoder:
        def encode(self, states):
            return 3. * states, None

    states = torch.randn((16, 2), generator=torch.Generator().manual_seed(5), dtype=torch.float64)
    assert noise_amplification(Encoder(), states) == pytest.approx(9., abs=1e-12)


def test_gaussian_nll_and_normalized_mahalanobis():
    error = torch.tensor([[2., 6.]], dtype=torch.float64)
    var = torch.diag_embed(torch.tensor([[4., 9.]], dtype=error.dtype))
    nll, m2 = normal_scores(error, var)
    assert float(m2 / 2) == pytest.approx(2.5)
    assert float(nll) == pytest.approx((5 + math.log(36.) + 2 * math.log(2 * math.pi)) / 2)


def test_pearson_decorrelation():
    physical = torch.tensor([[-1.], [0.], [1.]])
    first_order = 2. * physical
    residual = torch.tensor([[1.], [-2.], [1.]])
    raw_mean, raw_max, _ = pearson_blocks(physical, first_order + residual)
    assert raw_mean == pytest.approx(2 / math.sqrt(7))
    assert raw_mean == pytest.approx(raw_max)
    assert pearson_blocks(physical, residual) == (0., 0., 0)


def test_wasserstein_and_alignment():
    m1 = torch.tensor([0., 0.], dtype=torch.float64)
    m2 = torch.tensor([1., 2.], dtype=torch.float64)
    cov1 = torch.diag(torch.tensor([4., 1.], dtype=m1.dtype))
    cov2 = torch.diag(torch.tensor([1., 0.], dtype=m1.dtype))
    assert float(wasserstein(m1, cov1, m2, cov2)) == pytest.approx(math.sqrt(7))
    assert matrix_alignment(2 * cov1, cov1) == pytest.approx((1., 1.))


def test_coverage_sharpness_and_nmse():
    mean = torch.tensor([[0.]], dtype=torch.float64)
    covariance = torch.tensor([[[4.]]], dtype=mean.dtype)
    samples = torch.tensor([[[-1.], [2.4], [3.8], [5.]]], dtype=mean.dtype)
    result = predictive_scores(samples, mean, covariance)
    for kind in ("ell", "marg"):
        for p, value in zip((68, 90, 95), (.25, .5, .75)):
            assert result[f"{kind}_{p}"] == value
    assert result["nmse"] == pytest.approx((1 + 2.4**2 + 3.8**2 + 25) / 16)
    assert result["trace"] == 4.
    assert result["logdet_per_dim"] == pytest.approx(math.log(4.))


@pytest.mark.parametrize("mode", ["bilinear", "control-lifted"])
def test_propagation_matches_scalar_autograd(mode):
    torch.manual_seed(1)
    model = ProbKoopmanStage1(2, 1, mode, latent=3).double()
    head = JacobianBlockCovHead(model, "diag").double()
    x0 = torch.tensor([[.1, -.2]], dtype=torch.float64)
    inputs = torch.tensor([[[.4], [-.8], [.2]]], dtype=x0.dtype)
    mean, covariance = propagate(model, head, "JacBlock-Diag", x0, inputs)
    z = model.lift(x0[0])
    S = x0.new_zeros((5, 5))
    for k, u in enumerate(inputs[0]):
        next_z = model(z, u)
        J = torch.autograd.functional.jacobian(lambda zz: model(zz, u), z)
        S = J @ S @ J.T + head.assemble(*head.components(model, z, u, next_z))
        torch.testing.assert_close(next_z[:2], mean[0, k], atol=1e-12, rtol=1e-12)
        torch.testing.assert_close(S[:2, :2], covariance[0, k], atol=1e-12, rtol=1e-12)
        z = next_z
    assert torch.linalg.eigvalsh(covariance).min() > 0.


def test_unstable_pendulum_matches_repository():
    from gym_env.pendulum import PendulumEnv

    scale = np.array([np.pi, 8.])
    state = np.array([.25, -.7])
    action = np.array([.4])
    env = PendulumEnv()
    env.reset_state(state.copy())
    expected = env.step(float(action[0] * 8))[0] / scale
    np.testing.assert_allclose(pendulum_step(state / scale, action), expected, atol=1e-15)
