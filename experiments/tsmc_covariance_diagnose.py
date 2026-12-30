"""Frozen-representation covariance optimization diagnostics (no controller changes).

Select checkpoints on NEW validation conditions, then evaluate on a separate test
set. All variants use identical training samples and frozen lifted coordinates.
"""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from tsmc_moments import Moments, System, collect_pairs, sample_cov, cov_score
from tsmc_covariance_audit import errors


def prepare(model, data):
    x, u, y = data
    with torch.no_grad():
        z = model.lift(x)
        targets = torch.cat([sample_cov(model.lift(chunk)) for chunk in y.split(32)])
    return z, u, targets


def summarize(model, data):
    z, u, target = data
    with torch.no_grad():
        pred = model.covariance(z, u)
        return dict(**errors(pred, target, model.n),
                    all_covariance_relative_error=float((pred-target).norm()/target.norm()),
                    nll=float(cov_score(pred, target)))


def pca_initialize(model, target):
    scale = model.cov_scale
    standardized = target.mean(0) / scale[:, None] / scale[None, :]
    values, vectors = torch.linalg.eigh(standardized)
    factor = vectors[:, -model.rank:] * values[-model.rank:].clamp_min(0).sqrt()
    diag = (standardized-factor @ factor.T).diagonal().clamp_min(1e-4)
    with torch.no_grad():
        model.cov_head[-1].weight.zero_()
        model.cov_head[-1].bias[:model.h*model.rank].copy_(factor.flatten())
        model.cov_head[-1].bias[model.h*model.rank:].copy_(diag + torch.log(-torch.expm1(-diag)))


def optimize(model, training, validation, args, name, folder):
    torch.manual_seed(args.optimizer_seed)
    model.net.requires_grad_(False)
    frozen = {k: v.clone() for k, v in model.net.state_dict().items()}
    z, u, target = training
    scale = model.cov_scale[:, None]*model.cov_scale[None, :]
    if name == 'pca_nll':
        pca_initialize(model, target)
    optimizer = torch.optim.Adam(model.cov_head.parameters(), lr=args.lr)
    best_loss, best_state, best_epoch = float('inf'), None, -1
    history = []
    started = time.monotonic()
    for epoch in range(args.epochs+1):
        warmup = name == 'warmstart_nll' and epoch <= args.warmup
        if epoch:
            if name == 'warmstart_nll' and epoch == args.warmup+1:
                optimizer = torch.optim.Adam(model.cov_head.parameters(), lr=args.lr)
            lr = args.lr if epoch <= args.epochs*.6 else args.lr*.1
            for group in optimizer.param_groups:
                group['lr'] = lr
            for ids in torch.randperm(len(z)).split(args.batch):
                prediction = model.covariance(z[ids], u[ids])
                loss = (((prediction-target[ids])/scale).square().mean() if warmup
                        else cov_score(prediction, target[ids]))
                if not torch.isfinite(loss):
                    raise FloatingPointError(f'{name} epoch {epoch}: nonfinite loss')
                optimizer.zero_grad(); loss.backward(); optimizer.step()
        if epoch % args.interval == 0 or epoch == args.epochs:
            train_metrics, val_metrics = summarize(model, training), summarize(model, validation)
            history.append(dict(epoch=epoch, objective='standardized_covariance_mse' if warmup else 'paper_nll',
                                train=train_metrics, validation=val_metrics))
            # Only exact paper-loss optimization checkpoints are eligible for selection.
            selection_value = val_metrics[args.selection]
            if not warmup and selection_value < best_loss:
                best_loss, best_epoch = selection_value, epoch
                best_state = copy.deepcopy(model.state_dict())
            print(json.dumps(dict(case=name, **history[-1])), flush=True)
    assert all(torch.equal(v, frozen[k]) for k, v in model.net.state_dict().items())
    model.load_state_dict(best_state)
    result = dict(case=name, selected_epoch=best_epoch, selection='minimum independent validation '+args.selection,
                  seconds=time.monotonic()-started, frozen_verified=True, history=history,
                  selected_train=summarize(model, training), selected_validation=summarize(model, validation))
    (folder/f'{name}_history.json').write_text(json.dumps(result, indent=2, allow_nan=False))
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--epochs', type=int, default=1200)
    p.add_argument('--warmup', type=int, default=200)
    p.add_argument('--interval', type=int, default=100)
    p.add_argument('--batch', type=int, default=64)
    p.add_argument('--lr', type=float, default=.001)
    p.add_argument('--optimizer-seed', type=int, default=71001)
    p.add_argument('--validation-pairs', type=int, default=64)
    p.add_argument('--test-pairs', type=int, default=128)
    p.add_argument('--repeats', type=int, default=2048)
    p.add_argument('--cov-floor', type=float, default=1e-10)
    p.add_argument('--selection', choices=['nll', 'learned_covariance_relative_error'], default='nll')
    p.add_argument('--development-only', action='store_true')
    p.add_argument('--validation-cache', type=Path)
    p.add_argument('--cases', nargs='+', choices=['continue_nll', 'pca_nll', 'warmstart_nll'],
                   default=['continue_nll', 'pca_nll', 'warmstart_nll'])
    args = p.parse_args()
    if args.epochs <= args.warmup:
        p.error('epochs must exceed warmup')
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    saved = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    cfg = saved['config']
    system = System('damping')
    try:
        original = Moments(system, cfg['latent'], cfg['rank'], args.cov_floor)
        original.load_state_dict(saved['model']); original.eval(); original.net.requires_grad_(False)
        with np.load(args.data) as stored:
            training = prepare(original, tuple(torch.from_numpy(stored['train_'+k]) for k in ('x', 'u', 'y')))
        if args.validation_cache:
            with np.load(args.validation_cache) as cache:
                validation = tuple(torch.from_numpy(cache['validation_'+k]) for k in ('z', 'u', 'cov'))
        else:
            validation = prepare(original, collect_pairs(system, args.validation_pairs, args.repeats,
                                                         cfg['sigma'], cfg['seed']+50000))
        eig = torch.linalg.eigvalsh(training[2])
        spectral = dict(median_eigenvalues=eig.median(0).values.tolist(),
                        top2_trace_fraction=float((eig[:, -2:].sum(-1)/eig.sum(-1)).mean()),
                        top3_trace_fraction=float((eig[:, -3:].sum(-1)/eig.sum(-1)).mean()))
        records, checkpoints = [], []
        for name in args.cases:
            model = copy.deepcopy(original)
            result = optimize(model, training, validation, args, name, args.output)
            checkpoint = args.output/f'{name}.pt'
            new_config = dict(cfg, covariance_diagnostic=name, covariance_parent=str(args.checkpoint), cov_floor=args.cov_floor)
            torch.save(dict(model=model.state_dict(), config=new_config, constant_cov=saved['constant_cov']), checkpoint)
            records.append(result); checkpoints.append(checkpoint)
        if args.development_only:
            report = dict(arguments={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                          target_spectrum=spectral, cases=records)
            (args.output/'report.json').write_text(json.dumps(report, indent=2, allow_nan=False))
            return
        # New held-out test conditions/noises are generated only after selection.
        testing = prepare(original, collect_pairs(system, args.test_pairs, args.repeats,
                                                  cfg['sigma'], cfg['seed']+60000))
        test_baselines = dict(original=summarize(original, testing),
                              constant=errors(saved['constant_cov'].expand_as(testing[2]), testing[2], system.n))
        np.savez_compressed(args.output/'evaluation_targets.npz', validation_z=validation[0].numpy(),
                            validation_u=validation[1].numpy(), validation_cov=validation[2].numpy(),
                            test_z=testing[0].numpy(), test_u=testing[1].numpy(), test_cov=testing[2].numpy())
        for result, checkpoint in zip(records, checkpoints):
            model = copy.deepcopy(original)
            model.load_state_dict(torch.load(checkpoint, weights_only=False)['model'])
            result['test'] = summarize(model, testing)
        report = dict(checkpoint=str(args.checkpoint), checkpoint_sha256=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
                      arguments={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                      validation_seed=cfg['seed']+50000, test_seed=cfg['seed']+60000,
                      target_spectrum=spectral, baselines=test_baselines, cases=records)
        (args.output/'report.json').write_text(json.dumps(report, indent=2, allow_nan=False))
        print(json.dumps(dict(spectrum=spectral, baselines=test_baselines,
                              results=[{k: r[k] for k in ('case', 'selected_epoch', 'test')} for r in records]), indent=2))
    finally:
        system.close()


if __name__ == '__main__':
    main()
