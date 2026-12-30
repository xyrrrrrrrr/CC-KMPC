"""Numerical equivalence checks for the new disturbance and controller paths."""

import numpy as np
import pytest
import torch

from cc_controller import ChanceConstrainedKMPC
from metrics import normal_scores
from model import ProbKoopmanStage1
from stage2 import head_factory

from experiments.rep_verification.data import pendulum_step
from experiments.route1_heteroscedastic import pendulum
from experiments.route1_heteroscedastic.calibration import gaussian_scores
from experiments.route1_heteroscedastic.control import Route1KMPC, covariance, extra_variance
from experiments.route1_heteroscedastic.panda_noise import DisturbedPanda


def test_pendulum_batch_matches_torque_injection():
    rng = np.random.default_rng(4109)
    x = rng.uniform(-.2, .2, (1024, 2))
    u = rng.uniform(-1., 1., (1024, 1))
    torque_draw, background = rng.normal(size=len(x)), rng.normal(size=x.shape)
    actual = pendulum.step(x, u, torque_draw, background)
    expected = pendulum_step(x, u + (pendulum.torque_std(x, u) * torque_draw / 8.)[:, None]) + .001 * background
    np.testing.assert_allclose(actual, expected, rtol=0., atol=5e-16)
    nominal = pendulum.conditional_covariance(x, u, .001)
    shifted = pendulum.conditional_covariance(x, u, .005)
    assert np.min(np.linalg.eigvalsh(nominal)) > 0.
    np.testing.assert_allclose(shifted - nominal, np.broadcast_to(.000024 * np.eye(2), shifted.shape), atol=1e-18)


def test_panda_reuses_exact_nominal_servo_and_injects_paired_background():
    panda = DisturbedPanda()
    try:
        rng = np.random.default_rng(4110)
        for _ in range(8):
            x, u = rng.uniform(-.2, .2, 14), rng.uniform(-1., 1., 7)
            panda.restart(x)
            expected = panda.step(u)
            panda.restart(x)
            np.testing.assert_array_equal(panda.disturbed_step(u, np.zeros(24)), expected)
            draw = rng.normal(size=24)
            panda.restart(x)
            a = panda.disturbed_step(u, draw, .001)
            panda.restart(x)
            b = panda.disturbed_step(u, draw, .005)
            np.testing.assert_allclose(b - a, .004 * draw[10:], rtol=0., atol=2e-16)
    finally:
        panda.close()


@pytest.mark.parametrize("mode", ["bilinear", "control-lifted"])
def test_same_covariance_increment_and_unchanged_jac_controller(mode):
    torch.manual_seed(4111)
    torch.set_num_threads(1)
    model = ProbKoopmanStage1(2, 1, mode).double().eval().requires_grad_(False)
    h, n = model.h, model.n
    jac = head_factory(model, "JacBlock-LRD").double().eval().requires_grad_(False)
    blackbox = head_factory(model, "BlackBox-LRD").double().eval().requires_grad_(False)
    x, u = torch.rand((5, n), dtype=torch.float64), torch.rand((5, 1), dtype=torch.float64)
    z = model.lift(x)
    prediction = model(z, u)
    delta = extra_variance("Const-Cov+Shift", .005)
    identity = torch.eye(n, dtype=z.dtype).expand(5, -1, -1)
    tangent = torch.cat((identity, model.encoder_mean_jacobian(prediction[:, :n])), dim=-2)
    for head in (jac, blackbox, .001 * torch.eye(h, dtype=z.dtype)):
        base = covariance(model, head, z, u, prediction)
        shifted = covariance(model, head, z, u, prediction, delta)
        torch.testing.assert_close(shifted - base, delta * tangent @ tangent.transpose(-2, -1))
        assert torch.linalg.eigvalsh(shifted).min() > 0.
    args = (model, jac, np.eye(n), np.eye(1), np.eye(n), np.zeros((1, h)), np.eye(n), .1 * np.ones(n))
    old, new = ChanceConstrainedKMPC(*args, physical_shift=delta), Route1KMPC(*args, variance_increment=delta)
    refs = np.zeros((6, n))
    for value in x.numpy():
        np.testing.assert_allclose(old.compute_control(value, refs), new.compute_control(value, refs), atol=2e-12)
        np.testing.assert_allclose(old.diag["covariance"], new.diag["covariance"], atol=1e-14)
        np.testing.assert_allclose(old.diag["slack"], new.diag["slack"], atol=1e-12)


def test_monte_carlo_batch_scoring_equals_individual_scoring():
    rng = torch.Generator().manual_seed(4112)
    residuals = torch.randn((5, 30, 7), generator=rng, dtype=torch.float64)
    raw = torch.randn((5, 7, 7), generator=rng, dtype=torch.float64)
    covariance_matrix = raw @ raw.transpose(-2, -1) + .02 * torch.eye(7, dtype=raw.dtype)
    batch = gaussian_scores(residuals, torch.linalg.cholesky(covariance_matrix))
    individual = normal_scores(residuals, covariance_matrix[:, None])
    for a, b in zip(batch, individual):
        torch.testing.assert_close(a, b)
