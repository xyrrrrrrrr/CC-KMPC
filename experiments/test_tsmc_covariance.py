"""Analytic checks for covariance calibration, independent of fitted performance."""
import unittest
import numpy as np
import torch
from tsmc_moments import sample_cov, cov_score, transition, System


class CovarianceChecks(unittest.TestCase):
    def test_linear_lift_recovers_variances_and_cross_covariances(self):
        rng = np.random.default_rng(20261201)
        noise = rng.uniform(-np.sqrt(3), np.sqrt(3), (200000, 2)) * [.02, .05]
        lifting = np.array([[1., 0.], [0., 1.], [2., -3.], [-1., .5]])
        samples = torch.from_numpy(noise @ lifting.T + np.array([4., -8., 2., 1.]))
        expected = torch.from_numpy(lifting @ np.diag(np.array([.02, .05])**2) @ lifting.T)
        measured = sample_cov(samples)
        self.assertLess(float((measured-expected).norm()/expected.norm()), .01)
        # A persistent deterministic bias must not be absorbed into covariance.
        torch.testing.assert_close(sample_cov(samples+100), measured, rtol=1e-10, atol=1e-12)

    def test_paper_loss_has_stationary_point_at_true_spd_covariance(self):
        target = torch.tensor([[.3, .1], [.1, .2]], dtype=torch.float64)
        estimate = target.clone().requires_grad_()
        grad, = torch.autograd.grad(cov_score(estimate, target), estimate)
        torch.testing.assert_close(grad, torch.zeros_like(grad), atol=1e-12, rtol=0)
        self.assertGreater(float(cov_score(2*target, target)), float(cov_score(target, target)))

    def test_noise_and_input_affinity_match_assumptions(self):
        system = System('damping')
        rng = np.random.default_rng(123)
        x = np.array([.4, -.7])
        try:
            a = transition(system, x, np.array([0.]), 0., rng)
            b = transition(system, x, np.array([1.]), 0., rng)
            c = transition(system, x, np.array([.3]), 0., rng)
            np.testing.assert_allclose(c, a+.3*(b-a), atol=1e-12)
            samples = np.stack([transition(system, x, np.array([1.]), .02, rng)-b for _ in range(20000)])
            self.assertLessEqual(np.linalg.norm(samples, axis=1).max(), np.sqrt(3)*.02*np.linalg.norm(system.scale))
            self.assertTrue(np.all(np.abs(samples.mean(0)) < 5*.02*system.scale/np.sqrt(len(samples))))
            np.testing.assert_allclose(np.diag(np.cov(samples.T)), (.02*system.scale)**2, rtol=.03)
        finally:
            system.close()


if __name__ == '__main__':
    torch.set_num_threads(1)
    unittest.main()
