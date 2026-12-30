"""Numerical parity with existing scalar implementation before tuning."""
import argparse
import unittest
import numpy as np
import torch
from tsmc_control_validate import Controller, scenarios, simulate
from tsmc_control_diagnose import BatchController, simulate_batch

CHECKPOINT = None


class Checks(unittest.TestCase):
    def test_batched_action_lift_derivative_and_causal_filter(self):
        for lam, alpha, horizon in [(0., 0., 1), (1000., .02, 20), (3000., .1, 50)]:
            config = dict(r=.02, uncertainty=lam, alpha=alpha, horizon=horizon, qvelocity=.1, static=False)
            batched = BatchController(CHECKPOINT, config); batched.reset(3)
            scalars = [Controller(CHECKPOINT, horizon=horizon, uncertainty=lam, residual_alpha=alpha) for _ in range(3)]
            x = np.array([[.2, -.4], [.9, 1.], [-.3, .2]])
            ref = np.array([.1, .2]); nxtref = np.array([.104, .198])
            for step in range(5):
                z = batched.lift(x)
                np.testing.assert_allclose(z, np.stack([c.lift(a) for c, a in zip(scalars, x)]), atol=1e-12)
                jac = batched.sensitivity(z)
                for j, c in enumerate(scalars):
                    J = c.covariance_features(z[j], np.zeros(1))[1]
                    np.testing.assert_allclose(jac[j], J.T@J, atol=1e-12)
                u, pred, _ = batched.action(x, batched.lift(ref[None])[0], batched.lift(nxtref[None])[0])
                for j, c in enumerate(scalars):
                    us, ps, _ = c.action(x[j], ref, nxtref)
                    np.testing.assert_allclose(u[j], us[0], atol=3e-10)
                    np.testing.assert_allclose(pred[j], ps, atol=1e-12)
                    c.update(.95*x[j], ps)
                x *= .95; batched.update(x, pred)
                np.testing.assert_allclose(batched.rhat, np.stack([c.rhat for c in scalars]), atol=1e-12)

    def test_complete_trajectories_and_cost_match_scalar(self):
        config = dict(r=.02, uncertainty=1000., alpha=.02, horizon=50, qvelocity=.1, static=False)
        scene = scenarios(37, 3, 80, .02, 'tracking', 1.)
        rows, arrays = simulate_batch(BatchController(CHECKPOINT, config), scene)
        result, trajectories = simulate(Controller(CHECKPOINT, horizon=50, uncertainty=1000., residual_alpha=.02), scene, keep=True)
        for j, tr in enumerate(trajectories):
            np.testing.assert_allclose(arrays['states'][j], tr['states'], atol=1e-10)
            np.testing.assert_allclose(arrays['controls'][j], tr['controls'][:, 0], atol=1e-9)
            self.assertAlmostEqual(rows[j]['cost'], result['trials'][j]['cost'], places=10)
            self.assertAlmostEqual(rows[j]['cost'], rows[j]['tracking_cost']+rows[j]['input_cost']+rows[j]['failure_penalty'], places=12)


if __name__=='__main__':
    p = argparse.ArgumentParser(); p.add_argument('--checkpoint', required=True)
    args, rest = p.parse_known_args(); CHECKPOINT=args.checkpoint
    torch.set_num_threads(1)
    unittest.main(argv=['test_tsmc_diagnose.py']+rest)
