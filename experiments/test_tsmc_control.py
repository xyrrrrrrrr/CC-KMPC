"""Controller checks against direct finite-horizon optimization and autograd."""
import argparse
import unittest
import numpy as np
import torch
from tsmc_control_validate import Controller, riccati_gains

CHECKPOINT = None


class ControlChecks(unittest.TestCase):
    def test_first_gain_matches_stacked_finite_horizon_minimization(self):
        A = np.array([[1., .1], [0., .95]])
        B = np.array([[0.], [.1]])
        Q, R, Pf = np.diag([2., .1]), np.array([[.3]]), np.diag([4., 1.])
        x = np.array([.7, -.4])
        for horizon in [1, 2, 8]:
            gram, rhs = np.zeros((horizon, horizon)), np.zeros(horizon)
            for k in range(horizon+1):
                weight = Pf if k == horizon else Q
                M = np.zeros((2, horizon))
                for j in range(k):
                    M[:, j:j+1] = np.linalg.matrix_power(A, k-1-j)@B
                base = np.linalg.matrix_power(A, k)@x
                gram += M.T@weight@M
                rhs += M.T@weight@base
            gram += .3*np.eye(horizon)
            direct = -np.linalg.solve(gram, rhs)
            K, _ = riccati_gains(A, B, Q, R, Pf, horizon)
            np.testing.assert_allclose(K@x, direct[:1], atol=1e-12)

    def test_covariance_feature_gradient_and_psd(self):
        controller = Controller(CHECKPOINT)
        for x in [np.array([0., 0.]), np.array([.3, -.4])]:
            z = controller.lift(x)
            feature, jacobian = controller.covariance_features(z, np.zeros(1))
            zt = torch.tensor(z, dtype=torch.float64, requires_grad=True)
            covariance = controller.model.covariance(zt, torch.zeros(1, dtype=torch.float64))
            value = covariance.trace()
            grad, = torch.autograd.grad(value, zt)
            np.testing.assert_allclose(2*jacobian.T@feature, grad.numpy(), rtol=1e-10, atol=1e-12)
            self.assertAlmostEqual(float(value), float(feature@feature+controller.model.h*controller.model.cov_floor), places=12)
            self.assertGreaterEqual(np.linalg.eigvalsh(jacobian.T@jacobian).min(), -1e-12)

    def test_constant_covariance_identical_to_no_covariance_controller(self):
        baseline = Controller(CHECKPOINT, residual_alpha=.05)
        constant = Controller(CHECKPOINT, uncertainty=10000, residual_alpha=.05, constant=True)
        x, ref = np.array([.5, -.2]), np.zeros(2)
        for _ in range(4):
            ub, pb, _ = baseline.action(x, ref, ref)
            uc, pc, _ = constant.action(x, ref, ref)
            np.testing.assert_array_equal(ub, uc)
            np.testing.assert_array_equal(pb, pc)
            x = .95*x
            baseline.update(x, pb); constant.update(x, pc)
            np.testing.assert_array_equal(baseline.rhat, constant.rhat)

    def test_residual_uses_projected_applied_input_and_is_causal(self):
        controller = Controller(CHECKPOINT, r=1e-5, residual_alpha=.1)
        x, ref = np.array([1., 1.]), np.zeros(2)
        before = controller.rhat.copy()
        u, predicted, _ = controller.action(x, ref, ref)
        np.testing.assert_array_equal(controller.rhat, before)
        self.assertLessEqual(abs(u[0]), 8.)
        with torch.no_grad():
            expected = controller.model.mean(torch.from_numpy(controller.lift(x)),
                                            torch.from_numpy(u/controller.limit), controller.mode).numpy()
        np.testing.assert_allclose(predicted, expected, atol=1e-12)
        next_x = np.array([.9, .8])
        controller.update(next_x, predicted)
        np.testing.assert_allclose(controller.rhat, .1*(controller.lift(next_x)-expected), atol=1e-12)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', required=True)
    args, rest = parser.parse_known_args()
    CHECKPOINT = args.checkpoint
    torch.set_num_threads(1)
    unittest.main(argv=['test_tsmc_control.py']+rest)
