"""Paired noise/mismatch sweeps of the EXISTING Section V controller.

The feedback law and tuning are frozen. Each nonzero noise level has a matched
conditional mean and covariance calibration with the same frozen encoder.
Changed plant parameters are NEVER used in calibration. No test-driven tuning.
"""
import argparse
import contextlib
import copy
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import shutil
from types import SimpleNamespace

for name in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[name] = '1'
import numpy as np
import torch
from tsmc_moments import Moments, System, collect_pairs
from tsmc_covariance_diagnose import prepare, optimize, summarize
from tsmc_covariance_audit import errors
from tsmc_mean_refit import collect
from tsmc_control_validate import Controller, scenarios, simulate
from tsmc_control_study import paired_interval


SIGMAS = [0., .005, .01, .02, .04]
STRENGTHS = [0., .5, 1., 2.]
METHODS = ['base', 'covariance', 'residual', 'full', 'static_sensitivity']


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf-8')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def tag(value):
    return f'{value:g}'.replace('.', 'p')


def cases():
    result = []
    for task in ('regulation', 'tracking'):
        for sigma in SIGMAS:
            for strength in (0., 1.):
                result.append(dict(task=task, sigma=sigma, mismatch=strength, axis='noise'))
        for strength in (.5, 2.):
            result.append(dict(task=task, sigma=.02, mismatch=strength, axis='mismatch'))
    return result


def case_name(case):
    return f"{case['task']}_sigma_{tag(case['sigma'])}_m_{tag(case['mismatch'])}"


def initialize(args):
    args.output.mkdir(parents=True, exist_ok=False)
    source = args.output/'source'; source.mkdir()
    files = ['tsmc_control_sweep.py', 'tsmc_control_validate.py', 'tsmc_control_study.py',
             'tsmc_moments.py', 'tsmc_covariance_diagnose.py', 'tsmc_covariance_audit.py',
             'tsmc_mean_refit.py', 'test_tsmc_control.py', 'test_tsmc_sweep.py']
    for name in files:
        shutil.copy2(Path(__file__).parent/name, source/name)
    protocol = dict(parent=str(args.checkpoint), parent_sha256=sha(args.checkpoint),
                    sigma_levels=SIGMAS, mismatch_multipliers=STRENGTHS,
                    mismatch_formula='gravity=9.8+1.96*m; damping=1-.3*m',
                    cases=cases(), methods=METHODS, horizon=50, r=.02,
                    uncertainty=1000., residual_alpha=.02, steps=400, dt=.02,
                    test_seed_blocks=[280001, 290001, 300001], trials_per_seed=16,
                    fixed_tuning='all gains/weights/settings from previous validation; no new controller search',
                    noise='iid uniform(-sqrt(3),sqrt(3))*sigma*[pi,8], additive at each step',
                    pairing='same initial states and standardized noise for all amplitudes, mismatch levels and methods; seeds differ by task only',
                    covariance_fit=dict(train_pairs=256, train_repeats=128, seed=81001,
                                        validation_pairs=64, validation_repeats=2048, validation_seed=181001,
                                        initialization='previous head, covariance scales/floor scaled by noise ratio',
                                        epochs=6000, lr=.001, batch=64, interval=100,
                                        selection='minimum validation learned covariance Frobenius error',
                                        loss='centered covariance NLL', calibration_inputs=[0., 1.],
                                        floor='1e-5*(sigma/.02)^2; zero-noise diagnostic uses zero cov_scale and 1e-12 floor'),
                    mean_fit=dict(train_pairs=2048, train_repeats=128, train_seed=140001,
                                  validation_pairs=256, validation_repeats=2048, validation_seed=140002,
                                  ridges=[1e-10, 1e-8, 1e-6, 1e-4, 1e-2],
                                  selection='minimum validation lifted conditional-mean RMSE',
                                  nominal_parameters_only=True),
                    calibration_test=dict(pairs=128, repeats=4096, seed=241001,
                                          extra_control_range_test='same test states with alternating physical inputs -8,+8'),
                    original_sigma_model='sigma=.02 reuses original checkpoint exactly',
                    failure='nonfinite state or |theta|>pi or |omega|>8; missing-step cost 100',
                    evaluation='5*angle_error^2+.1*velocity_error^2+.02*u^2; tail uses fixed last 200 steps, completed episodes only, failure counts always reported',
                    constant_covariance='derivative is zero: exactly equivalent to residual method; not duplicated',
                    scope='one frozen representation; new independent rollout seeds, not independent model training replicates',
                    source_hashes={name: sha(source/name) for name in files})
    write(args.output/'protocol.json', protocol)


def fit_mean(model, system, sigma, folder):
    snapshot = copy.deepcopy(model.state_dict())
    train = collect(model, system, 2048, 128, 140001, sigma)
    validation = collect(model, system, 256, 2048, 140002, sigma)
    X, Y = train[:2]; V, T = validation[:2]
    scale = np.maximum(np.std(X, axis=0), 1e-6); D = X/scale
    rows, fits = [], []
    for ridge in [1e-10, 1e-8, 1e-6, 1e-4, 1e-2]:
        W = np.linalg.solve(D.T@D/len(D)+ridge*np.eye(D.shape[1]), D.T@Y/len(D))/scale[:, None]
        error = V@W-T
        rows.append(dict(ridge=ridge, physical_mean_rmse=float(np.sqrt(np.mean(error[:, :2]**2))),
                         lifted_mean_rmse=float(np.sqrt(np.mean(error**2)))))
        fits.append(W)
    selected = int(np.argmin([row['lifted_mean_rmse'] for row in rows])); W = fits[selected]
    with torch.no_grad():
        model.net.lA.weight.copy_(torch.from_numpy(W[:model.h].T))
        model.net.lB0.weight.copy_(torch.from_numpy(W[model.h:model.h+1].T))
        model.net.lBbilinear.weight.copy_(torch.from_numpy(W[model.h+1:].T))
    changed = {'net.lA.weight', 'net.lB0.weight', 'net.lBbilinear.weight'}
    assert all(torch.equal(v, snapshot[k]) for k, v in model.state_dict().items() if k not in changed)
    np.savez_compressed(folder/'mean_calibration.npz', train_features=X, train_mean=Y,
                        validation_features=V, validation_mean=T)
    return dict(candidates=rows, selected=rows[selected], encoder_and_covariance_frozen=True)


def calibrate_one(parent, root, sigma):
    torch.set_num_threads(1)
    folder = Path(root)/f'model_sigma_{tag(sigma)}'; folder.mkdir()
    with (folder/'calibration.log').open('w') as log, contextlib.redirect_stdout(log):
        saved = torch.load(parent, map_location='cpu', weights_only=False)
        cfg = dict(saved['config']); system = System('damping')
        try:
            model = Moments(system, cfg['latent'], cfg['rank'], cfg.get('cov_floor', 1e-5))
            model.load_state_dict(saved['model']); model.eval(); model.net.requires_grad_(False)
            encoder_snapshot = {k: v.clone() for k, v in model.net.state_dict().items()
                                if k not in ('lA.weight', 'lB0.weight', 'lBbilinear.weight')}
            record = dict(sigma=sigma, parent_sha256=sha(parent))
            training = prepare(model, collect_pairs(system, 256, 128, sigma, 81001))
            validation = prepare(model, collect_pairs(system, 64, 2048, sigma, 181001))
            constant = training[2].mean(0)
            np.savez_compressed(folder/'covariance_calibration.npz',
                                train_z=training[0].numpy(), train_u=training[1].numpy(), train_cov=training[2].numpy(),
                                validation_z=validation[0].numpy(), validation_u=validation[1].numpy(), validation_cov=validation[2].numpy())
            if sigma == .02:
                shutil.copy2(parent, folder/'model.pt')
                record['reuse_original_checkpoint'] = True
            else:
                with torch.no_grad():
                    model.cov_scale.mul_(sigma/.02)
                model.cov_floor = 1e-5*(sigma/.02)**2 if sigma else 1e-12
                if sigma:
                    opts = SimpleNamespace(optimizer_seed=81001, lr=.001, epochs=6000, batch=64,
                                           interval=100, selection='learned_covariance_relative_error', warmup=0)
                    fitted = optimize(model, training, validation, opts, 'continue_nll', folder)
                    record['covariance_fit'] = {k: fitted[k] for k in
                                              ('selected_epoch', 'frozen_verified', 'selected_validation')}
                else:
                    record['covariance_fit'] = 'zero process noise: zero stochastic covariance, constant numerical floor only'
                record['mean_fit'] = fit_mean(model, system, sigma, folder)
                cfg.update(sigma=sigma, cov_floor=model.cov_floor, sweep_parent=str(parent))
                torch.save(dict(model=model.state_dict(), config=cfg, constant_cov=constant), folder/'model.pt')
            assert all(torch.equal(v, model.net.state_dict()[k]) for k, v in encoder_snapshot.items())
            record['encoder_unchanged'] = True
            record['checkpoint_sha256'] = sha(folder/'model.pt')
            # All model selection above precedes the following fresh calibration test.
            raw = collect_pairs(system, 128, 4096, sigma, 241001)
            testing = prepare(model, raw)
            if sigma:
                record['covariance_test'] = summarize(model, testing)
                record['constant_covariance_test'] = errors(constant.expand_as(testing[2]), testing[2], model.n)
            else:
                record['zero_noise_empirical_covariance_max'] = float(testing[2].abs().max())
            # Check extrapolation to actually used actuator range, without fitting on it.
            rng = np.random.default_rng(241002)
            wide_u = np.where(np.arange(len(raw[0]))[:, None] % 2, 8., -8.)
            physical_x = raw[0].numpy()*system.scale
            nominal = physical_x+.02*np.stack((physical_x[:, 1], -9.8*np.sin(physical_x[:, 0])-physical_x[:, 1]
                                               +np.cos(physical_x[:, 0])*wide_u[:, 0]), -1)
            wide_y = (nominal[:, None]+rng.uniform(-np.sqrt(3), np.sqrt(3), (len(physical_x), 4096, 2))
                      *sigma*system.scale)/system.scale
            wide = prepare(model, (raw[0], torch.from_numpy(wide_u/system.limit), torch.from_numpy(wide_y)))
            if sigma:
                record['covariance_test_full_input_range'] = summarize(model, wide)
            ctrl = Controller(folder/'model.pt')
            jac = [ctrl.covariance_features(z, np.zeros(1))[1] for z in training[0].numpy()]
            static = np.mean([j.T@j for j in jac], axis=0)
            np.save(folder/'static_sensitivity.npy', static)
            np.savez_compressed(folder/'covariance_test.npz', z=testing[0].numpy(), u=testing[1].numpy(),
                                target=testing[2].numpy(), prediction=model.covariance(*testing[:2]).detach().numpy(),
                                wide_target=wide[2].numpy(), wide_prediction=model.covariance(*wide[:2]).detach().numpy())
            write(folder/'calibration_report.json', record)
            return record
        finally:
            system.close()


def simulate_job(root, case, seed, trials, steps):
    torch.set_num_threads(1)
    root = Path(root); folder = root/case_name(case); folder.mkdir(exist_ok=True)
    model_folder = root/f"model_sigma_{tag(case['sigma'])}"
    scenario = scenarios(seed, trials, steps, case['sigma'], case['task'], case['mismatch'])
    np.savez_compressed(folder/f'scenario_{seed}.npz', initial=scenario['initial'], noise=scenario['noise'],
                        reference=scenario['reference'])
    settings = dict(horizon=50, r=.02)
    configs = dict(base=dict(uncertainty=0., residual_alpha=0.),
                   covariance=dict(uncertainty=1000., residual_alpha=0.),
                   residual=dict(uncertainty=0., residual_alpha=.02),
                   full=dict(uncertainty=1000., residual_alpha=.02),
                   static_sensitivity=dict(uncertainty=1000., residual_alpha=.02,
                                           static_sensitivity=np.load(model_folder/'static_sensitivity.npy')))
    info = []
    for method, config in configs.items():
        result, trajectories = simulate(Controller(model_folder/'model.pt', **settings, **config), scenario, keep=True)
        for row, trajectory in zip(result['trials'], trajectories):
            states, controls = trajectory['states'], trajectory['controls']
            row.update(seed=seed, tail_cost=None, tail_control_energy=None, fixed_tail_angle_rmse=None)
            if not row['failed'] and len(controls) == steps:
                error = states-scenario['reference']
                tail_error = error[steps//2:steps]
                tail_u = controls[steps//2:steps, 0]
                row.update(tail_cost=float(np.mean(5*tail_error[:, 0]**2+.1*tail_error[:, 1]**2+.02*tail_u**2)),
                           tail_control_energy=float(np.mean(tail_u**2)),
                           fixed_tail_angle_rmse=float(np.sqrt(np.mean(tail_error[:, 0]**2))))
        write(folder/f'{method}_{seed}.json', result)
        np.savez_compressed(folder/f'{method}_{seed}.npz',
                            **{f'{key}_{j}': tr[key] for j, tr in enumerate(trajectories) for key in ('states', 'controls')})
        info.append(dict(method=method, **result['summary']))
    return dict(case=case_name(case), seed=seed, results=info)


def aggregate(root):
    root = Path(root); protocol = json.loads((root/'protocol.json').read_text())
    summaries, comparisons, audit = [], [], []
    for case in cases():
        folder = root/case_name(case); combined = {}
        for method in METHODS:
            trials = []; checked = 0
            for block in protocol['test_seed_blocks']:
                seed = block+int(case['task']=='tracking')
                result = json.loads((folder/f'{method}_{seed}.json').read_text())
                trials.extend(result['trials'])
                with np.load(folder/f'scenario_{seed}.npz') as scenario, np.load(folder/f'{method}_{seed}.npz') as data:
                    expected = scenarios(seed, protocol['trials_per_seed'], protocol['steps'], case['sigma'], case['task'], case['mismatch'])
                    np.testing.assert_array_equal(scenario['initial'], expected['initial'])
                    np.testing.assert_array_equal(scenario['noise'], expected['noise'])
                    for j in range(protocol['trials_per_seed']):
                        states, controls = data[f'states_{j}'], data[f'controls_{j}']
                        np.testing.assert_array_equal(states[0], scenario['initial'][j])
                        assert np.max(np.abs(controls), initial=0) <= 8.+1e-12
                        old = states[:-1]; g, b = 9.8+1.96*case['mismatch'], 1.-.3*case['mismatch']
                        nominal = old+.02*np.stack((old[:, 1], -g*np.sin(old[:, 0])-b*old[:, 1]
                                                   +np.cos(old[:, 0])*controls[:, 0]), -1)
                        np.testing.assert_allclose(states[1:]-nominal, scenario['noise'][j, :len(controls)], atol=2e-12, rtol=1e-10)
                        checked += 1
            keys = [k for k in trials[0] if k not in ('trial', 'seed')]
            summary = {k: (float(np.mean([r[k] for r in trials if r[k] is not None]))
                           if any(r[k] is not None for r in trials) else None) for k in keys}
            summaries.append(dict(**case, condition=case_name(case), method=method, episodes=len(trials), summary=summary))
            combined[method] = trials
            audit.append(dict(condition=case_name(case), method=method, episodes=checked,
                              paired_initial_noise_and_input_limits_verified=True))
        for baseline, candidate in [('base', 'covariance'), ('base', 'residual'), ('base', 'full'),
                                    ('static_sensitivity', 'full'), ('residual', 'full')]:
            comp = dict(**case, baseline=baseline, candidate=candidate)
            for metric in ('cost', 'angle_rmse', 'control_energy'):
                comp[metric] = paired_interval(combined[baseline], combined[candidate], metric)
            paired = [(b, c) for b, c in zip(combined[baseline], combined[candidate])
                      if b['tail_cost'] is not None and c['tail_cost'] is not None]
            comp['tail_paired_completed_episodes'] = len(paired)
            if paired:
                b, c = map(list, zip(*paired))
                for metric in ('tail_cost', 'fixed_tail_angle_rmse', 'tail_control_energy'):
                    comp[metric] = paired_interval(b, c, metric)
            comparisons.append(comp)
    report = dict(protocol=protocol, summaries=summaries, comparisons=comparisons,
                  calibration=[json.loads((root/f'model_sigma_{tag(s)}'/'calibration_report.json').read_text()) for s in SIGMAS])
    write(root/'report.json', report); write(root/'pairing_audit.json', audit)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, default=Path('results/tsmc_control_mean_refit_20261201/model.pt'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--phase', choices=['calibrate', 'run', 'aggregate'], required=True)
    parser.add_argument('--workers', type=int, default=8)
    args = parser.parse_args(); torch.set_num_threads(1)
    if args.phase == 'calibrate':
        initialize(args)
        with ProcessPoolExecutor(max_workers=min(5, args.workers)) as pool:
            futures = [pool.submit(calibrate_one, args.checkpoint, args.output, sigma) for sigma in SIGMAS]
            for f in as_completed(futures):
                result = f.result(); print(json.dumps(dict(phase='calibrated', **result)), flush=True)
        write(args.output/'models_locked.json', {tag(s): sha(args.output/f'model_sigma_{tag(s)}'/'model.pt') for s in SIGMAS})
    elif args.phase == 'run':
        protocol = json.loads((args.output/'protocol.json').read_text())
        locked = json.loads((args.output/'models_locked.json').read_text())
        assert all(sha(args.output/f'model_sigma_{tag(s)}'/'model.pt') == locked[tag(s)] for s in SIGMAS)
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures = []
            for case in cases():
                for block in protocol['test_seed_blocks']:
                    seed = block+int(case['task']=='tracking')
                    if all((args.output/case_name(case)/f'{m}_{seed}.json').exists() and
                           (args.output/case_name(case)/f'{m}_{seed}.npz').exists() for m in METHODS):
                        continue
                    futures.append(pool.submit(simulate_job, args.output, case, seed, protocol['trials_per_seed'], protocol['steps']))
            for f in as_completed(futures):
                print(json.dumps(dict(phase='test', **f.result())), flush=True)
        aggregate(args.output)
    else:
        aggregate(args.output)


if __name__ == '__main__':
    main()
