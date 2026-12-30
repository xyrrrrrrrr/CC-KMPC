"""Ensemble check of the controller's feedback preview and serial runtime."""

import argparse
from dataclasses import replace
import json
from pathlib import Path
from time import perf_counter

from tsmc_koopman_kalman_pilot import (ALPHA, CONDITIONS, HORIZON, SIGMA, configuration,
                                     deterministic_plant, moment_scores, observed_noise_scores, write)

import numpy as np
import torch

from tsmc_control_validate import Controller, plant_step, riccati_gains, scenarios


def feedback_audit(path: Path) -> list:
    rows = []
    controller = Controller(path, horizon=HORIZON, r=.02, residual_alpha=ALPHA,
                            refinement=configuration(True, False))
    for i, (task, mismatch) in enumerate(CONDITIONS):
        scene = scenarios(5730001 + i, 2, 120, SIGMA, task, mismatch)
        reference = scene['reference']
        for trial in range(2):
            controller.reset()
            x = scene['initial'][trial].copy()
            for k in range(90):
                u, prediction, _ = controller.action(x, reference[k], reference[k + 1])
                x = plant_step(x, u, scene['noise'][trial, k], mismatch)
                controller.update(x, prediction)
            z, zr, zn = map(controller.lift, (x, reference[90], reference[91]))
            B, g = controller.coupling(z)
            A = controller.A + controller.local.delta
            R = controller.R / (g[:, None] * g[None, :])
            Kx, Kr = riccati_gains(A, B, controller.Q, R, controller.Pf, HORIZON)
            previews = {'local': controller._preview(z, zr, zn, A, B, Kx, Kr, g)}
            local_action = previews['local'].controls[0].numpy() * controller.limit
            default = controller.refinement
            try:
                controller.refinement = replace(default, rollout_mode='koopman_kalman')
                joint_action, _, _ = controller.compute_control(x, reference[90], reference[91])
                previews['joint'] = controller.last_rollout
            finally:
                controller.refinement = default

            rng = np.random.default_rng(5740001 + 100 * i + trial)
            ensemble_size = 2048
            samples = np.broadcast_to(x, (ensemble_size, len(x))).copy()
            coupling_inverse = np.linalg.pinv(B, rcond=1e-10)
            for h in range(HORIZON):
                target = zr if h == 0 else zn
                ff = coupling_inverse @ (zn - A @ target)
                lift = controller.model.lift(torch.from_numpy(samples / controller.scale)).numpy()
                effective = (lift - target) @ Kx.T + Kr @ controller.rhat + ff
                commands = np.clip(effective / g, -1, 1) * controller.limit
                if h == 0:
                    for preview in previews.values():
                        np.testing.assert_allclose(preview.controls[0].numpy() * controller.limit, commands[0], atol=1e-12)
                samples = deterministic_plant(samples, commands, mismatch)
                samples += rng.uniform(-np.sqrt(3), np.sqrt(3), samples.shape) * SIGMA * controller.scale
                if h + 1 not in (1, 5, 15, HORIZON):
                    continue
                values = controller.model.lift(torch.from_numpy(samples / controller.scale)).numpy()
                true_mean, true_cov = values.mean(0), np.cov(values.T)
                for method, preview in previews.items():
                    mean = preview.mean[h + 1].numpy()
                    cov = preview.covariance[h + 1].numpy()
                    scores = observed_noise_scores(values, np.broadcast_to(mean, values.shape),
                                                   np.broadcast_to(cov, (len(values), *cov.shape)))
                    scores.update(moment_scores(mean, cov, true_mean, true_cov))
                    scores['min_eigenvalue'] = float(np.linalg.eigvalsh(cov).min())
                    rows.append(dict(task=task, mismatch=mismatch, trial=trial, horizon=h + 1,
                                     method=method, samples=ensemble_size,
                                     first_action_delta=float(np.linalg.norm(joint_action - local_action)), **scores))
    return rows


def time_controller(path: Path) -> dict:
    scene = scenarios(5750001, 1, 70, SIGMA, 'tracking', 1.)
    modes = {'ema': configuration(False, False), 'local': configuration(True, False),
             'joint': configuration(True, True)}
    statistics = {}
    for horizon in (15, 30, 50):
        statistics[horizon] = {}
        for mode, refinement in modes.items():
            controller = Controller(path, horizon=horizon, r=.02, residual_alpha=ALPHA, refinement=refinement)
            actions, updates = [], []
            x = scene['initial'][0].copy()
            reference = scene['reference']
            for k in range(len(scene['noise'][0])):
                start = perf_counter()
                u, prediction, _ = controller.action(x, reference[k], reference[k + 1])
                action_time = perf_counter() - start
                next_x = plant_step(x, u, scene['noise'][0, k], 1.)
                start = perf_counter()
                controller.update(next_x, prediction)
                update_time = perf_counter() - start
                x = next_x
                if k >= 10:
                    actions.append(1000 * action_time)
                    updates.append(1000 * update_time)
            total = np.array(actions) + np.array(updates)
            statistics[horizon][mode] = dict(samples=len(total), median_ms=float(np.median(total)),
                                             p95_ms=float(np.percentile(total, 95)),
                                             update_median_ms=float(np.median(updates)),
                                             fraction_above_20_ms=float(np.mean(total > 20.)))
    return statistics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pilot', type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    protocol = json.loads((args.pilot / 'protocol.json').read_text())
    result = {}
    for mode, checkpoint in protocol['checkpoints'].items():
        path = Path(checkpoint['path'])
        result[mode] = dict(feedback_preview=feedback_audit(path), latency=time_controller(path))
        print(mode, 'feedback and timing done', flush=True)
    write(args.pilot / 'feedback_audit.json', result)


if __name__ == '__main__':
    main()
