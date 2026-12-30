"""Validation selection followed by paired, independently seeded closed-loop tests."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from tsmc_control_validate import Controller, scenarios, simulate


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False))


def condition_list():
    return [(task, mismatch) for task in ('regulation', 'tracking') for mismatch in (False, True)]


def mean_cost(rows):
    return float(np.mean([r['summary']['cost'] for r in rows]))


def paired_interval(baseline, candidate, key='cost'):
    b = np.array([r[key] for r in baseline]); c = np.array([r[key] for r in candidate])
    indices = np.random.default_rng(880001).integers(0, len(b), (4000, len(b)))
    reduction = 1-c[indices].mean(1)/b[indices].mean(1)
    return dict(relative_reduction=float(1-c.mean()/b.mean()), ci95=np.quantile(reduction, [.025, .975]).tolist(),
                unit='paired independent episode, fixed model and controller settings')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--cov-training-data', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--validation-trials', type=int, default=8)
    p.add_argument('--test-trials-per-seed', type=int, default=16)
    p.add_argument('--steps', type=int, default=400)
    p.add_argument('--resume-validation', action='store_true')
    args = p.parse_args(); args.output.mkdir(parents=True, exist_ok=args.resume_validation)
    if args.resume_validation and (args.output/'selection.json').exists():
        raise ValueError('Cannot revise selection after final-test stage started')
    torch.set_num_threads(1)
    protocol = dict(checkpoint=str(args.checkpoint), checkpoint_sha256=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
                    validation_seeds=[170001+i for i in range(4)], test_seed_blocks=[180001, 190001, 200001],
                    horizon=50, horizon_selection='best base-controller mean cost over two development tracking conditions, H in {20,50}',
                    uncertainty_candidates=[0., 1000., 3000., 10000.], residual_candidates=[0., .02, .1, .3],
                    common_r=.02, physical_cost_Q=[5., .1], physical_cost_R=.02,
                    covariance_weight='lambda * I in normalized lifted coordinates', covariance_u_ref_physical=0.,
                    Q_eff='Q_tilde + lambda * J_f.T @ J_f, tr(Sigma)=||f||^2+constant',
                    residual='causal EWMA of observed next lift minus prediction at APPLIED input',
                    physical_input_limits=[-8., 8.], sigma=.02, noise='iid bounded zero-mean uniform, same as representation training',
                    mismatch=dict(gravity=11.76, damping=.7), nominal=dict(gravity=9.8, damping=1.),
                    initial_box=[[-.8, .8], [-.5, .5]], steps=args.steps, dt=.02,
                    tracking_reference='theta=.35 sin(.6 t), omega=.21 cos(.6 t)',
                    failure='nonfinite state or leaving |theta|<=pi, |omega|<=8; missing steps cost 100 each',
                    validation_trials=args.validation_trials, test_trials_per_seed=args.test_trials_per_seed,
                    extra_baselines='static mean covariance sensitivity; baseline with independently validation-tuned R',
                    full_selection='minimum validation cost among positive uncertainty weight AND positive residual alpha; disabled factors remain explicit ablations',
                    scope='same frozen representation, covariance and refitted bilinear mean for all methods; simulated pendulum')
    write(args.output/'protocol.json', protocol)
    controller = Controller(args.checkpoint)
    with np.load(args.cov_training_data) as training:
        static = np.mean([controller.covariance_features(z, np.zeros(1))[1].T@controller.covariance_features(z, np.zeros(1))[1]
                          for z in training['train_z']], axis=0)
    np.save(args.output/'static_sensitivity.npy', static)
    validation = [scenarios(seed, args.validation_trials, args.steps, .02, task, mismatch)
                  for seed, (task, mismatch) in zip(protocol['validation_seeds'], condition_list())]
    previous = json.loads((args.output/'validation_progress.json').read_text()) if args.resume_validation else dict(options=[], results=[])
    options, val_results = previous['options'], previous['results']
    for weight in protocol['uncertainty_candidates']:
        for alpha in protocol['residual_candidates']:
            config = dict(horizon=50, uncertainty=weight, residual_alpha=alpha, r=.02)
            if config in options:
                continue
            rows = []
            for s in validation:
                result, _ = simulate(Controller(args.checkpoint, **config), s)
                rows.append(dict(task=s['task'], mismatch=s['mismatch'], **result))
            options.append(config); val_results.append(rows)
            write(args.output/'validation_progress.json', dict(options=options, results=val_results))
            print(json.dumps(dict(phase='validation', config=config, mean_cost=mean_cost(rows))), flush=True)
    eligible = [i for i, config in enumerate(options) if config['uncertainty']>0 and config['residual_alpha']>0]
    best = min(eligible, key=lambda i: mean_cost(val_results[i]))
    selected = options[best]
    # Joint hyperparameters are shared across four factorial ablations.
    methods = dict(base=dict(horizon=50, r=.02, uncertainty=0., residual_alpha=0.),
                   covariance=dict(selected, residual_alpha=0.), residual=dict(selected, uncertainty=0.),
                   full=selected, static_sensitivity=dict(selected, static_sensitivity=static))
    # A stronger non-probabilistic comparison: tune R on the same validation data.
    r_candidates = [.005, .01, .02, .05, .1]
    r_records = []
    for r in r_candidates:
        config = dict(horizon=50, r=r, uncertainty=0., residual_alpha=selected['residual_alpha'])
        rows = [simulate(Controller(args.checkpoint, **config), s)[0] for s in validation]
        r_records.append(dict(r=r, mean_cost=mean_cost(rows)))
    chosen_r = min(r_records, key=lambda row: row['mean_cost'])['r']
    methods['tuned_nominal'] = dict(horizon=50, r=chosen_r, uncertainty=0., residual_alpha=selected['residual_alpha'])
    selection = dict(selected=selected, selected_validation_cost=mean_cost(val_results[best]),
                     best_over_all_ablations=options[int(np.argmin([mean_cost(rows) for rows in val_results]))],
                     r_candidates=r_records, tuned_nominal_r=chosen_r,
                     methods={name: {k: ('static_sensitivity.npy' if isinstance(v, np.ndarray) else v) for k, v in conf.items()}
                              for name, conf in methods.items()},
                     constant_covariance_equivalence='exactly residual method: state derivative of constant covariance is zero; analytically and numerically checked')
    write(args.output/'selection.json', selection)
    # Freeze all settings before drawing test disturbances and initial states.
    summaries, comparisons = [], []
    for index, (task, mismatch) in enumerate(condition_list()):
        condition = f'{task}_'+('mismatch' if mismatch else 'nominal')
        folder = args.output/condition; folder.mkdir()
        combined = {name: [] for name in methods}
        for block in protocol['test_seed_blocks']:
            seed = block+index
            s = scenarios(seed, args.test_trials_per_seed, args.steps, .02, task, mismatch)
            np.savez_compressed(folder/f'scenario_{seed}.npz', initial=s['initial'], noise=s['noise'], reference=s['reference'])
            for name, config in methods.items():
                result, trajectories = simulate(Controller(args.checkpoint, **config), s, keep=True)
                for row in result['trials']:
                    row['seed'] = seed
                combined[name].extend(result['trials'])
                write(folder/f'{name}_{seed}.json', result)
                arrays = {f'{key}_{j}': trajectory[key] for j, trajectory in enumerate(trajectories) for key in ('states', 'controls')}
                np.savez_compressed(folder/f'{name}_{seed}.npz', **arrays)
                print(json.dumps(dict(phase='test', condition=condition, seed=seed, method=name, **result['summary'])), flush=True)
        for name, trials in combined.items():
            summary = {key: float(np.mean([r[key] for r in trials if r[key] is not None]))
                       for key in trials[0] if key not in ('trial', 'seed')}
            summaries.append(dict(condition=condition, method=name, episodes=len(trials), summary=summary))
        for reference, candidate in [('base', 'covariance'), ('base', 'residual'), ('base', 'full'),
                                      ('residual', 'full'), ('covariance', 'full'),
                                      ('static_sensitivity', 'full'), ('tuned_nominal', 'full')]:
            comparisons.append(dict(condition=condition, baseline=reference, candidate=candidate,
                                    cost=paired_interval(combined[reference], combined[candidate]),
                                    angle_rmse=paired_interval(combined[reference], combined[candidate], 'angle_rmse')))
        write(args.output/'report.json', dict(protocol=protocol, selection=selection, summaries=summaries, comparisons=comparisons))


if __name__ == '__main__':
    main()
