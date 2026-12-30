"""Paired held-out validation for the Koopman–Kalman refinement."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
import hashlib
import itertools
import json
import os
from pathlib import Path
import shutil

for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '1'

import numpy as np
import torch

from tsmc_control_validate import Controller, scenarios, simulate
from tsmc_koopman_kalman import LocalOperator, RefinementConfig, joseph_update, rollout_moments
from tsmc_total_residual import gaussian_metrics
from tsmc_window_study import paired


RHO = .01
ALPHA = .05
SIGMA = .02
HORIZON = 30
STEPS = 300
TRIALS = 12
CONDITIONS = tuple(itertools.product(('regulation', 'tracking'), (0., 1.)))
METHODS = {
    'baseline': (0., False, False),
    'ema': (ALPHA, False, False),
    'local': (ALPHA, True, False),
    'kalman': (ALPHA, False, True),
    'joint': (ALPHA, True, True),
}
ANCHOR_STEPS = (60, 150)
ANCHOR_TRIALS = 4
ENSEMBLE = 384


def write(path: Path, value) -> None:
    path.write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf-8')


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def configuration(use_local: bool, use_kalman: bool) -> RefinementConfig:
    return RefinementConfig(enable_local_adapt=use_local,
                            rollout_mode='koopman_kalman' if use_kalman else 'open_loop',
                            pseudo_observation_variance=RHO)


def deterministic_plant(x: np.ndarray, u: np.ndarray, mismatch: float) -> np.ndarray:
    g, damping = 9.8 + 1.96 * mismatch, 1. - .3 * mismatch
    derivative = np.stack((x[..., 1], -g * np.sin(x[..., 0]) - damping * x[..., 1]
                           + np.cos(x[..., 0]) * u[..., 0]), axis=-1)
    return x + .02 * derivative


def simulate_case(mode: str, path: Path, case_id: int, method: str):
    torch.set_num_threads(1)
    task, mismatch = CONDITIONS[case_id]
    seed = 5710001 + case_id
    scene = scenarios(seed, TRIALS, STEPS, SIGMA, task, mismatch)
    alpha, use_local, use_kalman = METHODS[method]
    refinement = configuration(use_local, use_kalman) if use_local or use_kalman else None
    controller = Controller(path, horizon=HORIZON, r=.02, uncertainty=0.,
                            residual_alpha=alpha, refinement=refinement)
    assert controller.mode == mode
    result, paths = simulate(controller, scene, keep=True)
    for row, trajectory in zip(result['trials'], paths):
        row.update(task=task, mismatch=mismatch, seed=seed)
        x, u = trajectory['states'], trajectory['controls']
        assert np.all(np.abs(u) <= controller.limit)
        np.testing.assert_array_equal(x[0], scene['initial'][row['trial']])
        np.testing.assert_allclose(x[1:] - deterministic_plant(x[:-1], u, mismatch),
                                   scene['noise'][row['trial'], :len(u)], atol=1e-12, rtol=1e-10)
        # The legacy simulator returns only states and controls. A finite
        # terminated episode should end on a physical bound violation.
        exceeded_bounds = bool(np.any(np.abs(x[-1]) > [np.pi, 8.]))
        if row['failed'] and not exceeded_bounds:
            raise RuntimeError(f'{mode}/{task}/{method} terminated without a state bound violation')
    return mode, case_id, method, result['trials'], paths


def conditional_moments(controller: Controller, states: np.ndarray, controls: np.ndarray,
                        mismatch: float, order: int = 8) -> tuple[np.ndarray, np.ndarray]:
    nodes, weights = np.polynomial.legendre.leggauss(order)
    nodes = np.array(list(itertools.product(nodes, repeat=2)))
    weights = np.outer(weights, weights).ravel() / 4
    deterministic = deterministic_plant(states, controls, mismatch)
    means, covs = [], []
    for chunk in np.array_split(deterministic, max(1, (len(states) + 127) // 128)):
        samples = chunk[:, None] + nodes * (np.sqrt(3) * SIGMA * controller.scale)
        lifted = controller.model.lift(torch.from_numpy(samples / controller.scale)).numpy()
        mean = np.einsum('bpj,p->bj', lifted, weights)
        centered = lifted - mean[:, None]
        cov = np.einsum('bpi,bpj,p->bij', centered, centered, weights)
        np.testing.assert_allclose(mean[:, :2], chunk / controller.scale, atol=1e-12)
        np.testing.assert_allclose(cov[:, :2, :2], np.broadcast_to(SIGMA**2 * np.eye(2), (len(cov), 2, 2)), atol=1e-12)
        means.append(mean)
        covs.append(cov)
    return np.concatenate(means), np.concatenate(covs)


def observed_noise_scores(actual: np.ndarray, mean: np.ndarray, cov: np.ndarray) -> dict:
    scores = gaussian_metrics(actual, mean, cov)
    return {name: float(scores[name].mean()) for name in ('nll', 'crps', 'coverage90', 'joint_coverage90')}


def moment_scores(mean: np.ndarray, cov: np.ndarray, true_mean: np.ndarray, true_cov: np.ndarray) -> dict:
    return dict(mean_mse=float(np.mean((mean - true_mean)**2)),
                covariance_mse=float(np.mean((cov - true_cov)**2)),
                covariance_power=float(np.mean(true_cov**2)),
                trace=float(np.trace(cov, axis1=-2, axis2=-1).mean()),
                true_trace=float(np.trace(true_cov, axis1=-2, axis2=-1).mean()))


def ensemble_checkpoints(controller: Controller, initial: np.ndarray, controls: np.ndarray,
                          mismatch: float, rng: np.random.Generator) -> dict:
    state = np.broadcast_to(initial, (ENSEMBLE, 2)).copy()
    ensembles = {}
    for step, u in enumerate(controls, start=1):
        state = deterministic_plant(state, u, mismatch)
        state += rng.uniform(-np.sqrt(3), np.sqrt(3), state.shape) * SIGMA * controller.scale
        if step in (1, 5, 15, HORIZON):
            ensembles[step] = controller.model.lift(torch.from_numpy(state / controller.scale)).numpy()
    return ensembles


def forecast_case(mode: str, path: Path, case_id: int, paths: list):
    """Chronologically replay identical EMA-controlled traces for every method."""
    torch.set_num_threads(1)
    task, mismatch = CONDITIONS[case_id]
    controller = Controller(path)
    model = controller.model
    fit_config = configuration(True, False)
    one_step = {method: [] for method in METHODS}
    horizon_rows = {method: [] for method in METHODS}
    for trial, trajectory in enumerate(paths):
        states, controls = trajectory['states'], trajectory['controls']
        u = torch.from_numpy(controls / controller.limit)
        lift = model.lift(torch.from_numpy(states / controller.scale))
        global_mean = model.mean(lift[:-1], u, mode)
        head = model.covariance(lift[:-1], u)
        actual = lift[1:].numpy()
        error = actual - global_mean.numpy()
        truth_mean, truth_cov = conditional_moments(controller, states[:-1], controls, mismatch)
        if trial == 0:
            check_mean, check_cov = conditional_moments(controller, states[:3], controls[:3], mismatch, 12)
            np.testing.assert_allclose(check_mean, truth_mean[:3], atol=1e-9, rtol=1e-7)
            np.testing.assert_allclose(check_cov, truth_cov[:3], atol=1e-9, rtol=1e-7)
        local = LocalOperator(model.h, fit_config)
        filtered_error, filtered_state = np.zeros(model.h), np.zeros(model.h)
        per_method = {method: ([], []) for method in METHODS}
        identity = dict(task=task, mismatch=mismatch, trial=trial, seed=5710001 + case_id)
        for k, z in enumerate(lift[:-1]):
            at_anchor = trial < ANCHOR_TRIALS and k in ANCHOR_STEPS and k + HORIZON <= len(u)
            if at_anchor:
                rng = np.random.default_rng(5720001 + case_id * 10000 + trial * 1000 + k)
                ensembles = ensemble_checkpoints(controller, states[k], controls[k:k+HORIZON], mismatch, rng)
            for method, (alpha, use_local, use_kalman) in METHODS.items():
                residual = filtered_error if alpha else np.zeros(model.h)
                delta = None
                if use_local:
                    delta = z.new_tensor(local.delta)
                    residual = residual - local.delta @ filtered_state
                residual = z.new_tensor(residual)
                mean, cov = global_mean[k] + residual, head[k]
                if delta is not None:
                    mean = mean + delta @ z
                if use_kalman:
                    mean, cov = joseph_update(mean, cov, global_mean[k], RHO)
                per_method[method][0].append(mean.numpy())
                per_method[method][1].append(cov.numpy())
                if at_anchor:
                    fixed_controls = u[k:k+HORIZON]
                    preview = rollout_moments(z, HORIZON, lambda step, state: fixed_controls[step],
                                              lambda state, action: model.mean(state, action, mode),
                                              model.covariance_factors, configuration(use_local, use_kalman),
                                              residual, delta)
                    for h, samples in ensembles.items():
                        prediction = preview.mean[h].numpy()
                        covariance = preview.covariance[h].numpy()
                        scores = observed_noise_scores(samples, np.broadcast_to(prediction, samples.shape),
                                                       np.broadcast_to(covariance, (len(samples), *covariance.shape)))
                        scores.update(moment_scores(prediction, covariance, samples.mean(0), np.cov(samples.T)))
                        horizon_rows[method].append(dict(**identity, anchor=k, horizon=h, **scores))
            local.update(z.numpy(), error[k])
            filtered_error = (1 - ALPHA) * filtered_error + ALPHA * error[k]
            filtered_state = (1 - ALPHA) * filtered_state + ALPHA * z.numpy()
        for method, (means, covariances) in per_method.items():
            mean, cov = np.stack(means), np.stack(covariances)
            scores = observed_noise_scores(actual, mean, cov)
            scores.update(moment_scores(mean, cov, truth_mean, truth_cov))
            one_step[method].append(dict(**identity, steps=len(u), **scores))
    return mode, case_id, one_step, horizon_rows


def summarize(rows: list, names: list) -> dict:
    return {name: float(np.mean([r[name] for r in rows if r[name] is not None]))
            if any(r[name] is not None for r in rows) else None for name in names}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bilinear', type=Path, required=True)
    parser.add_argument('--lifted', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=8)
    args = parser.parse_args()
    checkpoints = {'bilinear': args.bilinear, 'lifted': args.lifted}
    args.output.mkdir(parents=True)
    sources = args.output / 'source'
    sources.mkdir()
    for name in ('tsmc_koopman_kalman_pilot.py', 'tsmc_koopman_kalman.py', 'tsmc_moments.py',
                 'tsmc_control_validate.py', 'test_tsmc_koopman_kalman.py'):
        shutil.copy2(Path(__file__).with_name(name), sources / name)
    write(args.output / 'protocol.json', dict(
        sigma=SIGMA, steps=STEPS, sample_seconds=.02, trials_per_condition=TRIALS,
        conditions=CONDITIONS, seeds=[5710001 + i for i in range(len(CONDITIONS))],
        H=HORIZON, control_r=.02, uncertainty_cost_weight=0.,
        methods={m: dict(residual_alpha=a, **asdict(configuration(l, k))) for m, (a, l, k) in METHODS.items()},
        checkpoints={m: dict(path=str(p), sha256=sha256(p)) for m, p in checkpoints.items()},
        sources={p.name: sha256(p) for p in sources.glob('*.py')},
        selection='Fixed defaults and original pilot residual alpha, no selection using test episodes.',
        one_step='Common EMA trajectories. Forecast before record of current transition; 8x8 quadrature reference.',
        multi_step='First four common traces per condition, starts at 60 and 150, 384 new independent branches per anchor. Same fixed input sequence for predictions and plant ensemble.',
        control='Matched initial states and noise. Same Q/R/H; explicit paired interventions. No online refit of covariance head.',
        inference='4000 paired episode bootstrap draws stratified by task/mismatch for cost and one-step accuracy. Multi-step summaries are descriptive.'))

    def empty_records():
        return {mode: {method: [] for method in METHODS} for mode in checkpoints}

    control, one_step, multi_step = empty_records(), empty_records(), empty_records()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs = [pool.submit(simulate_case, mode, path, case_id, method)
                for method in ('ema', 'joint', 'kalman', 'local', 'baseline')
                for mode, path in checkpoints.items() for case_id in range(len(CONDITIONS))]
        shadow_jobs = []
        for i, job in enumerate(as_completed(jobs), start=1):
            mode, case_id, method, rows, paths = job.result()
            control[mode][method].extend(rows)
            if method == 'ema':
                shadow_jobs.append(pool.submit(forecast_case, mode, checkpoints[mode], case_id, paths))
            print(f'control {i}/{len(jobs)} {mode} {CONDITIONS[case_id]} {method}', flush=True)
        for job in as_completed(shadow_jobs):
            mode, case_id, one, many = job.result()
            for method in METHODS:
                one_step[mode][method].extend(one[method])
                multi_step[mode][method].extend(many[method])
            print(f'forecast {mode} {CONDITIONS[case_id]}', flush=True)
    for name, values in (('control', control), ('one_step', one_step), ('multi_step', multi_step)):
        write(args.output / f'{name}_episodes.json', values)

    control_keys = ['cost', 'failed', 'angle_rmse', 'velocity_rmse', 'tail_angle_mse',
                    'control_energy', 'saturation_rate', 'latency_median_ms']
    score_keys = ['mean_mse', 'covariance_mse', 'covariance_power', 'nll', 'crps', 'coverage90', 'joint_coverage90', 'trace', 'true_trace']
    comparisons = [('baseline', 'ema'), ('ema', 'local'), ('ema', 'kalman'), ('ema', 'joint'), ('local', 'joint'), ('baseline', 'joint')]
    result = {}
    for mode in checkpoints:
        result[mode] = dict(
            control={m: summarize(rows, control_keys) for m, rows in control[mode].items()},
            control_by_condition={f'{task}_{mismatch:g}': {m: summarize([r for r in rows if (r['task'], r['mismatch']) == (task, mismatch)], control_keys)
                                                           for m, rows in control[mode].items()}
                                  for task, mismatch in CONDITIONS},
            one_step={m: summarize(rows, score_keys) for m, rows in one_step[mode].items()},
            multi_step={m: {h: summarize([r for r in rows if r['horizon'] == h], score_keys)
                            for h in (1, 5, 15, HORIZON)} for m, rows in multi_step[mode].items()},
            paired={f'{base}_vs_{candidate}': dict(
                control={k: paired(control[mode][base], control[mode][candidate], k) for k in ('cost', 'angle_rmse', 'velocity_rmse')},
                one_step={k: paired(one_step[mode][base], one_step[mode][candidate], k) for k in ('mean_mse', 'covariance_mse', 'nll', 'crps')})
                    for base, candidate in comparisons},
        )
    write(args.output / 'report.json', result)
    print('COMPLETE', flush=True)


if __name__ == '__main__':
    main()
