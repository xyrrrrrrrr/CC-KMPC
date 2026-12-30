"""Locked-protocol, three-seed confirmation of covariance calibration.

Representation is one fixed checkpoint. Seeds vary covariance-head initialization,
training conditions and independent disturbances, validation conditions, and SGD.
No representation/control-performance generalization claim is implied.
"""
import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from tsmc_moments import Moments, System, collect_pairs, sample_cov, cov_score
from tsmc_covariance_audit import errors, correlation
from tsmc_covariance_diagnose import prepare, optimize, summarize


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def comparison(pred, target, n):
    result = errors(pred, target, n)
    result['all_covariance_relative_error'] = float((pred-target).norm()/target.norm())
    result['physical_covariance_relative_error'] = float((pred[:, :n, :n]-target[:, :n, :n]).norm()/target[:, :n, :n].norm())
    return result


def bootstrap_reduction(pred, constant, truth, n):
    """Paired condition bootstrap, not treating correlated matrix entries as samples."""
    a = (pred[:, n:, n:]-truth[:, n:, n:]).square().sum((-1, -2)).numpy()
    b = (constant[:, n:, n:]-truth[:, n:, n:]).square().sum((-1, -2)).numpy()
    rng = np.random.default_rng(2026120101)
    indices = rng.integers(0, len(a), (2000, len(a)))
    reduction = 1 - np.sqrt(a[indices].sum(-1)/b[indices].sum(-1))
    return dict(mean=float(1-np.sqrt(a.sum()/b.sum())),
                ci95=np.quantile(reduction, [.025, .975]).tolist(),
                unit='test condition; conditional on this frozen representation and trained head')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    saved = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    cfg = saved['config']
    # Protocol is written before fitting or generating the final test set.
    protocol = dict(representation=str(args.checkpoint), representation_sha256=sha(args.checkpoint),
                    covariance_seeds=[81001, 81002, 81003], train_pairs=256, train_repeats=128,
                    validation_pairs=64, validation_repeats=2048,
                    final_test_pairs=256, final_test_repeats=4096, final_test_seed=930001,
                    epochs=6000, batch=64, lr=.001, lr_decay_epoch=3600,
                    cov_floor=1e-5, rank=cfg['rank'], loss='paper covariance NLL only; no warmup',
                    selection='minimum validation learned-coordinate covariance relative Frobenius error every 100 epochs',
                    primary_success='each seed reduces learned covariance, variance, offdiagonal, cross covariance and correlation errors by at least 50% vs raw constant training covariance',
                    scope='fixed representation, pendulum, sigma=.02, physical controls {0,1}',
                    source_hashes={name: sha(Path(__file__).parent/name) for name in
                                   ['tsmc_moments.py', 'tsmc_covariance_diagnose.py', 'tsmc_covariance_replicate.py']})
    (args.output/'protocol.json').write_text(json.dumps(protocol, indent=2))
    system = System('damping')
    models, constants, records = [], [], []
    try:
        for seed in protocol['covariance_seeds']:
            torch.manual_seed(seed)
            model = Moments(system, cfg['latent'], cfg['rank'], protocol['cov_floor'])
            model.net.load_state_dict({k.removeprefix('net.'): v for k, v in saved['model'].items() if k.startswith('net.')})
            model.net.requires_grad_(False); model.eval()
            training = prepare(model, collect_pairs(system, 256, 128, cfg['sigma'], seed))
            validation = prepare(model, collect_pairs(system, 64, 2048, cfg['sigma'], seed+100000))
            constant = training[2].mean(0)
            with torch.no_grad():
                model.cov_scale.copy_(constant.diagonal().clamp_min(1e-10).sqrt())
                model.cov_head[-1].bias[model.h*model.rank:].zero_()
            folder = args.output/f'seed_{seed}'; folder.mkdir()
            np.savez_compressed(folder/'calibration_data.npz', train_z=training[0].numpy(), train_u=training[1].numpy(),
                                train_cov=training[2].numpy(), validation_z=validation[0].numpy(),
                                validation_u=validation[1].numpy(), validation_cov=validation[2].numpy())
            options = SimpleNamespace(optimizer_seed=seed, lr=.001, epochs=6000, batch=64, interval=100,
                                      selection='learned_covariance_relative_error', warmup=0)
            result = optimize(model, training, validation, options, 'continue_nll', folder)
            new_cfg = dict(cfg, cov_floor=protocol['cov_floor'], covariance_seed=seed)
            torch.save(dict(model=model.state_dict(), config=new_cfg, constant_cov=constant), folder/'model.pt')
            records.append(dict(seed=seed, selected_epoch=result['selected_epoch'], frozen_verified=result['frozen_verified'],
                                selected_train=result['selected_train'], selected_validation=result['selected_validation']))
            models.append(model); constants.append(constant)
        (args.output/'selected_models.json').write_text(json.dumps(records, indent=2))
        # No final-test data have been used above.
        x, u, y = collect_pairs(system, 256, 4096, cfg['sigma'], protocol['final_test_seed'])
        testing = prepare(models[0], (x, u, y))
        z, u, truth = testing
        with torch.no_grad():
            first = torch.cat([sample_cov(models[0].lift(chunk[:, :2048])) for chunk in y.split(32)])
            second = torch.cat([sample_cov(models[0].lift(chunk[:, 2048:])) for chunk in y.split(32)])
            arrays = dict(x=x.numpy(), u=u.numpy(), empirical_cov=truth.numpy(),
                          half_a_cov=first.numpy(), half_b_cov=second.numpy())
            for record, model, constant in zip(records, models, constants):
                pred = model.covariance(z, u)
                baseline = constant.expand_as(truth)
                floored = baseline + protocol['cov_floor']*torch.eye(model.h, dtype=torch.float64)
                record['test'] = comparison(pred, truth, system.n)
                record['constant_baseline'] = comparison(baseline, truth, system.n)
                record['constant_same_floor_baseline'] = comparison(floored, truth, system.n)
                record['nll'] = dict(learned=float(cov_score(pred, truth)),
                                     constant_same_floor=float(cov_score(floored, truth)))
                record['relative_error_reductions'] = {key: 1-record['test'][key]/record['constant_baseline'][key]
                                                       for key in errors(pred, truth, system.n)}
                record['primary_success'] = all(v >= .5 for v in record['relative_error_reductions'].values())
                record['covariance_reduction_bootstrap'] = bootstrap_reduction(pred, baseline, truth, system.n)
                arrays[f'predicted_{record["seed"]}'] = pred.numpy()
                arrays[f'constant_{record["seed"]}'] = baseline.numpy()
            np.savez_compressed(args.output/'final_test_covariances.npz', **arrays)
            result = dict(protocol=protocol, all_seeds_success=all(r['primary_success'] for r in records),
                          independent_half_sample_disagreement=errors(first, second, system.n), results=records)
            (args.output/'report.json').write_text(json.dumps(result, indent=2, allow_nan=False))
            print(json.dumps(result, indent=2), flush=True)
    finally:
        system.close()


if __name__ == '__main__':
    main()
