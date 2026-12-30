"""Tune system-specific robust-controller parameters on a fixed validation set."""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
EVAL = ROOT / 'experiments' / 'rkvae.py'


def candidates(system, method):
    # Small, reproducible grids. Values are intentionally conservative because
    # every candidate is evaluated with identical initial states and noise.
    if method == 'tube_mpc':
        return [
            {'gain_scale': g, 'mpc_horizon': h, 'tube_radius': r}
            for g, h, r in ((3., 8, .03), (5., 12, .05), (8., 16, .08))
        ]
    if method == 'eso':
        return [
            {'eso_observer_gain': g, 'eso_compensation_gain': c}
            for g, c in ((.15, .25), (.25, .5), (.35, 1.), (.5, .5), (.65, .25))
        ]
    if method == 'hinf':
        return [
            {'hinf_gamma': g, 'hinf_disturbance': d}
            for g, d in ((5., .02), (10., .05), (20., .1))
        ]
    if method == 'ftsmc':
        return [
            {'ftsmc_lambda': l, 'ftsmc_k1': k1, 'ftsmc_k2': k2}
            for l, k1, k2 in ((.8, .6, .3), (1.2, 1., .5), (2., 1.2, .6), (3., 2., 1.))
        ]
    raise ValueError(method)


def score(metrics, system):
    if system == 'damping':
        # Success is the primary control objective; cost breaks ties.
        return (-float(metrics.get('success_rate') or 0.),
                float(metrics.get('completed_cost_mean') or np.inf))
    return (float(metrics.get('position_rmse_mean') or np.inf),
            float(metrics.get('completed_cost_mean') or np.inf))


def run(args):
    out_root = Path(args.output_root)
    out_root.mkdir(parents=True, exist_ok=True)
    best = {}
    records = []
    for system in args.systems:
        checkpoint = Path(args.damping_checkpoint if system == 'damping' else args.franka_checkpoint)
        horizon = args.horizon_damping if system == 'damping' else args.horizon_franka
        best[system] = {}
        for method in args.methods:
            method_records = []
            for index, values in enumerate(candidates(system, method)):
                output = out_root / system / method / f'candidate_{index:02d}'
                metrics_file = output / 'metrics.json'
                command = [sys.executable, str(EVAL), 'evaluate', '--checkpoint', str(checkpoint),
                           '--mode', 'lifted', '--controller', method, '--sigma', str(args.sigma),
                           '--seed', str(args.seed), '--trials', str(args.trials), '--horizon', str(horizon),
                           '--threads', str(args.threads), '--control-r', str(args.control_r),
                           '--output', str(output)]
                for key, value in values.items():
                    command += ['--' + key.replace('_', '-'), str(value)]
                if system == 'franka':
                    command += ['--task', args.task]
                if not metrics_file.exists():
                    print('TUNE', system, method, index, values, flush=True)
                    subprocess.run(command, check=True)
                metrics = json.loads(metrics_file.read_text())
                complete = [r for r in metrics['trials'] if r.get('completed')]
                position_values = [r.get('position_rmse_m') for r in complete if r.get('position_rmse_m') is not None]
                summary = dict(values, completion_rate=metrics['completion_rate'],
                               success_rate=metrics.get('success_rate'),
                               completed_cost_mean=metrics.get('completed_cost_mean'),
                               position_rmse_mean=(float(np.mean(position_values)) if position_values else None),
                               system=system, method=method, candidate=index)
                method_records.append(summary)
                records.append(summary)
            chosen = min(method_records, key=lambda row: score(row, system))
            best[system][method] = {key: value for key, value in chosen.items()
                                    if key in candidates(system, method)[0]}
    (out_root / 'tuning_results.json').write_text(json.dumps(records, indent=2, allow_nan=False))
    (out_root / 'best_params.json').write_text(json.dumps(best, indent=2, allow_nan=False))
    print(json.dumps(best, indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-root', type=Path, default=ROOT / 'results/robust_tuning')
    parser.add_argument('--damping-checkpoint', type=Path,
                        default=ROOT / 'results/e2_pendulum_norm_sampled_z_sigma002_theta2_eta001_200ep_gpu/train/best_lifted.pt')
    parser.add_argument('--franka-checkpoint', type=Path,
                        default=ROOT / 'results/e2_franka_e2_wide_norm_sampled_z_sigma001_200ep_cpu/rkvae_train/best_lifted.pt')
    parser.add_argument('--systems', nargs='+', choices=('damping', 'franka'), default=('damping', 'franka'))
    parser.add_argument('--methods', nargs='+', choices=('tube_mpc', 'eso', 'hinf', 'ftsmc'),
                        default=('tube_mpc', 'eso', 'hinf', 'ftsmc'))
    parser.add_argument('--sigma', type=float, default=.002)
    parser.add_argument('--trials', type=int, default=10)
    parser.add_argument('--seed', type=int, default=20001)
    parser.add_argument('--task', choices=('eight', 'star'), default='eight')
    parser.add_argument('--horizon-damping', type=int, default=200)
    parser.add_argument('--horizon-franka', type=int, default=300)
    parser.add_argument('--control-r', type=float, default=.1)
    parser.add_argument('--threads', type=int, default=1)
    run(parser.parse_args())
