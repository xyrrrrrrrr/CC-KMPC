"""Regression tests for the two-stage trainer and Koopman–Kalman controller."""

import importlib.util
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np
import torch

from tsmc_control_validate import Controller, affine_preview_gain, plant_step, scenarios, simulate
from tsmc_koopman_kalman import LocalOperator, RefinementConfig, joseph_update, rollout_moments
from tsmc_moments import Moments, System, collect_pairs, train


def load_legacy_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class RefinementTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.directory = TemporaryDirectory()
        cls.addClassCleanup(cls.directory.cleanup)
        system = System('damping')
        try:
            training = collect_pairs(system, 12, 8, .02, 93)
            validation = collect_pairs(system, 6, 16, .02, 94)
            cls.checkpoints = {}
            cls.training_audits = {}
            cls.training_runs = {}
            for mode in ('bilinear', 'lifted'):
                torch.manual_seed(95)
                model = Moments(system, latent=3, rank=2)
                args = SimpleNamespace(mode=mode, deterministic=False, beta=.001,
                                       epochs=2, cov_epochs=2, batch=4, cov_eval_every=1)
                stages = []
                original = model.set_training_stage

                def start_stage(stage):
                    previous_flags = {name: p.requires_grad for name, p in model.named_parameters()}
                    previous_gradients = {name: p.grad is not None for name, p in model.named_parameters()}
                    snapshot = {name: value.clone() for name, value in model.state_dict().items()}
                    original(stage)
                    flags = {name: p.requires_grad for name, p in model.named_parameters()}
                    gradients_cleared = all(p.grad is None for p in model.parameters())
                    stages.append((stage, snapshot, flags, gradients_cleared, previous_flags, previous_gradients))

                model.set_training_stage = start_stage
                torch.manual_seed(96)
                history, _ = train(model, training, args, validation)
                cls.training_runs[mode] = (training, validation, args, history)
                cls.training_audits[mode] = (stages, model)
                mode_env = os.environ.get(f'TSMC_TEST_{mode.upper()}_CHECKPOINT')
                path = Path(mode_env) if mode_env else Path(cls.directory.name) / f'{mode}.pt'
                if not mode_env:
                    torch.save(dict(config=dict(mode=mode, latent=3, rank=2, cov_floor=1e-5),
                                    model=model.state_dict()), path)
                cls.checkpoints[mode] = path
        finally:
            system.close()

    def test_real_training_updates_only_the_selected_stage_and_mode(self):
        for mode, (stages, model) in self.training_audits.items():
            with self.subTest(mode=mode):
                self.assertEqual([stage[0] for stage in stages], [1, 2])
                _, start, stage1, cleared1, _, _ = stages[0]
                _, middle, stage2, cleared2, _, stage1_grads = stages[1]
                self.assertTrue(cleared1 and cleared2)
                for name in stage1:
                    self.assertEqual(stage1[name], name.startswith('net.'))
                    self.assertEqual(stage2[name], name.startswith('cov_head.'))
                self.assertTrue(stage1_grads['net.lA.weight'])
                self.assertEqual(stage1_grads['net.lB0.weight'], mode == 'bilinear')
                self.assertEqual(stage1_grads['net.lB.weight'], mode == 'lifted')
                self.assertFalse(any(stage1_grads[name] for name in stage1 if name.startswith('cov_head.')))
                self.assertFalse(torch.equal(start['net.lA.weight'], middle['net.lA.weight']))
                for name, value in model.state_dict().items():
                    if name.startswith('net.'):
                        self.assertTrue(torch.equal(value, middle[name]), name)
                    if name.startswith('cov_head.'):
                        self.assertTrue(torch.equal(start[name], middle[name]), name)
                self.assertTrue(any(p.grad is not None for p in model.cov_head.parameters()))
                self.assertTrue(all(p.grad is None for p in model.net.parameters()))
                self.assertFalse(torch.equal(middle['cov_head.0.weight'], model.cov_head[0].weight))

    def test_default_trainer_and_closed_loop_match_archived_baseline(self):
        legacy_path = os.environ.get('TSMC_TEST_LEGACY_SOURCE')
        if not legacy_path:
            self.skipTest('Set TSMC_TEST_LEGACY_SOURCE to the pre-refinement source archive')
        legacy_root = Path(legacy_path)
        old_moments = load_legacy_module(legacy_root / 'tsmc_moments.py', 'legacy_tsmc_moments')
        old_control = load_legacy_module(legacy_root / 'tsmc_control_validate.py', 'legacy_tsmc_control')
        old_control.Moments = old_moments.Moments
        system = System('damping')
        try:
            for mode, path in self.checkpoints.items():
                with self.subTest(mode=mode):
                    training, validation, args, reference_history = self.training_runs[mode]
                    torch.manual_seed(95)
                    old_model = old_moments.Moments(system, latent=3, rank=2)
                    torch.manual_seed(96)
                    old_history, _ = old_moments.train(old_model, training, args, validation)
                    self.assertEqual(old_history, reference_history)
                    new_model = self.training_audits[mode][1]
                    for name, value in old_model.state_dict().items():
                        torch.testing.assert_close(value, new_model.state_dict()[name], atol=0, rtol=0)
                    old = old_control.Controller(path, horizon=7, residual_alpha=.05, uncertainty=20.)
                    new = Controller(path, horizon=7, residual_alpha=.05, uncertainty=20.)
                    case = scenarios(512, trials=2, steps=40, sigma=.02, task='tracking', mismatch=1.)
                    old_summary, old_paths = old_control.simulate(old, case, keep=True)
                    new_summary, new_paths = simulate(new, case, keep=True)
                    for key in old_summary['summary']:
                        if key != 'latency_median_ms':
                            self.assertEqual(old_summary['summary'][key], new_summary['summary'][key])
                    for old_traj, new_traj in zip(old_paths, new_paths):
                        for key in ('states', 'controls'):
                            np.testing.assert_array_equal(old_traj[key], new_traj[key])
        finally:
            system.close()

    def test_joseph_matches_information_form(self):
        matrix = torch.tensor([[1.0, .4, 0.], [.4, 2., .3], [0., .3, 1.5]], dtype=torch.float64)
        mean = torch.tensor([.2, .3, .4], dtype=torch.float64)
        reference = torch.tensor([-.2, .8, 1.], dtype=torch.float64)
        variance = .05
        updated, covariance = joseph_update(mean, matrix, reference, variance)
        expected_cov = torch.linalg.inv(torch.linalg.inv(matrix) + torch.eye(3, dtype=matrix.dtype) / variance)
        expected_mean = expected_cov @ (torch.linalg.solve(matrix, mean) + reference / variance)
        torch.testing.assert_close(covariance, expected_cov, atol=1e-13, rtol=1e-11)
        torch.testing.assert_close(updated, expected_mean, atol=1e-13, rtol=1e-11)

    def test_long_rollouts_in_both_modes_keep_strictly_positive_covariances(self):
        for mode, path in self.checkpoints.items():
            controller = Controller(path)
            model = controller.model
            z = torch.from_numpy(controller.lift(np.array([.3, -.2])))
            u = z.new_tensor([.31])
            F, d = model.covariance_factors(z, u)
            torch.testing.assert_close(F @ F.T + torch.diag(d), model.covariance(z, u), atol=1e-14, rtol=1e-12)
            for rollout_mode in ('open_loop', 'koopman_kalman'):
                with self.subTest(mode=mode, rollout_mode=rollout_mode):
                    result = rollout_moments(
                        z, 256, lambda step, state: -.2 * state[:1] + u,
                        lambda state, action: model.mean(state, action, mode),
                        model.covariance_factors, RefinementConfig(rollout_mode=rollout_mode),
                        residual=z.new_full(z.shape, .001), delta=.005 * torch.eye(len(z), dtype=z.dtype),
                    )
                    self.assertEqual(result.mean.shape, (257, model.h))
                    self.assertEqual(result.controls.shape, (256, 1))
                    self.assertEqual(result.covariance.shape, (257, model.h, model.h))
                    self.assertTrue(torch.isfinite(result.mean).all())
                    self.assertTrue((result.controls.abs() <= 1).all())
                    self.assertTrue((result.covariance[0] == 0).all())
                    for cov in (result.covariance[1:], result.prior_covariance):
                        torch.testing.assert_close(cov, cov.mT, atol=1e-13, rtol=1e-13)
                        self.assertGreater(float(torch.linalg.eigvalsh(cov).min()), 0.)

    def test_applied_input_causal_history_and_episode_reset(self):
        config = RefinementConfig(rollout_mode='koopman_kalman', enable_local_adapt=True,
                                  local_window=5, local_update_every=2, local_ridge=.01)
        for mode, path in self.checkpoints.items():
            controller = Controller(path, horizon=6, r=1e-6, residual_alpha=.05, refinement=config)
            x, zero = np.array([1., .8]), np.zeros(2)
            first_action, first_prediction, _ = controller.compute_control(x, zero, zero)
            states, errors = [], []
            filtered_residual = np.zeros(controller.model.h)
            filtered_state = np.zeros_like(filtered_residual)
            initial_global = {name: p.clone() for name, p in controller.model.state_dict().items()}
            saturated = False
            for step in range(7):
                with self.subTest(mode=mode, step=step):
                    u, prediction, _ = controller.compute_control(x, zero, zero)
                    self.assertTrue(np.all(abs(u) <= controller.limit))
                    saturated |= bool(np.any(abs(u) == controller.limit))
                    self.assertEqual(controller.local.count, step)
                    z = controller.lift(x)
                    global_prediction = controller.model.mean(torch.from_numpy(z), torch.from_numpy(u / controller.limit), mode).numpy()
                    np.testing.assert_allclose(prediction, global_prediction + controller.local.delta @ z, atol=1e-12)
                    next_x = plant_step(x, u, np.array([.002, -.005]), 1.)
                    error = controller.lift(next_x) - global_prediction
                    states.append(z)
                    errors.append(error)
                    controller.update(next_x, prediction)
                    np.testing.assert_allclose(controller.local.history[-1][1], error, atol=1e-12)
                    self.assertEqual(len(controller.local.history), min(step + 1, config.local_window))
                    filtered_residual = .95 * filtered_residual + .05 * error
                    filtered_state = .95 * filtered_state + .05 * z
                    np.testing.assert_allclose(controller.rhat, filtered_residual - controller.local.delta @ filtered_state, atol=1e-12)
                    x = next_x
            self.assertTrue(saturated, mode)
            self.assertGreater(np.linalg.norm(controller.local.delta), 0.)
            for name, value in controller.model.state_dict().items():
                torch.testing.assert_close(value, initial_global[name], atol=0, rtol=0)
            controller.reset()
            self.assertIsNone(controller.last_rollout)
            self.assertEqual(len(controller.local.history), 0)
            np.testing.assert_array_equal(controller.rhat, 0.)
            np.testing.assert_array_equal(controller.local.delta, 0.)
            action, prediction, _ = controller.compute_control(np.array([1., .8]), zero, zero)
            np.testing.assert_array_equal(action, first_action)
            np.testing.assert_array_equal(prediction, first_prediction)

    def test_ridge_recovers_state_slope_without_constant_offset(self):
        rng = np.random.default_rng(19)
        local = LocalOperator(2, RefinementConfig(enable_local_adapt=True, local_window=16, local_ridge=1e-8, local_update_every=4))
        true = np.array([[.03, -.2], [.1, .07]])
        for z in rng.normal(size=(24, 2)) + [.7, -1.]:
            local.update(z, true @ z + [2., -4.])
        np.testing.assert_allclose(local.delta, true, atol=2e-9)

    def test_affine_preview_first_action_matches_direct_solve(self):
        A, B = np.array([[.9, .25], [.0, .85]]), np.array([[.15], [.4]])
        Q, R, terminal = np.diag([2., .5]), np.array([[.2]]), np.diag([1., .9])
        offsets = np.array([[.3, -.1], [.2, .5], [.6, -.3], [-.2, .4]])
        horizon = len(offsets)
        state = np.zeros(2)
        sensitivity = np.zeros((2, horizon))
        gram, rhs = R.item() * np.eye(horizon), np.zeros(horizon)
        for k, offset in enumerate(offsets):
            state = A @ state + offset
            sensitivity = A @ sensitivity
            sensitivity[:, k:k+1] += B
            weight = terminal if k == horizon - 1 else Q
            gram += sensitivity.T @ weight @ sensitivity
            rhs += sensitivity.T @ weight @ state
        expected = -np.linalg.solve(gram, rhs)[0]
        np.testing.assert_allclose(affine_preview_gain(A, B, Q, R, terminal, offsets), [expected], atol=1e-13)

    def test_kalman_without_residual_changes_covariance_but_not_mean_or_action(self):
        for mode, path in self.checkpoints.items():
            cfg = RefinementConfig(rollout_mode='koopman_kalman')
            baseline = Controller(path, horizon=8)
            refined = Controller(path, horizon=8, refinement=cfg)
            x, zr, zn = np.array([.14, .12]), np.array([.1, .2]), np.array([.104, .199])
            u0, _, _ = baseline.compute_control(x, zr, zn)
            u1, _, _ = refined.compute_control(x, zr, zn)
            np.testing.assert_allclose(u0, u1, atol=1e-13)
            preview = refined.last_rollout
            torch.testing.assert_close(preview.mean[1:], preview.prior_mean, rtol=0, atol=1e-13)
            self.assertLess(float(torch.trace(preview.covariance[1])), float(torch.trace(preview.prior_covariance[0])))


if __name__ == '__main__':
    unittest.main()
