"""Fit the linear-in-parameters bilinear mean with frozen lifting/covariance.

Independent repeated noisy samples; no true dynamics/Jacobians used in fitting.
Additional ordinary input samples excite the full actuator range. Existing
Ubar={0,1} covariance calibration and learned representation remain unchanged.
"""
import argparse
import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from tsmc_moments import Moments, System, transition


def collect(model, system, count, repeats, seed, sigma):
    rng = np.random.default_rng(seed)
    x, u, means = [], [], []
    for start in range(0, count, 32):
        states = rng.uniform([-1.2, -2.], [1.2, 2.], (min(32, count-start), 2))
        controls = rng.uniform(-8, 8, (len(states), 1))
        samples = np.array([[system.norm(transition(system, a, b, sigma, rng)) for _ in range(repeats)]
                            for a, b in zip(states, controls)])
        with torch.no_grad():
            lifted = model.lift(torch.from_numpy(samples))
        x.append(states); u.append(controls); means.append(lifted.mean(1).numpy())
    x, u, target = np.concatenate(x), np.concatenate(u), np.concatenate(means)
    with torch.no_grad():
        z = model.lift(torch.from_numpy(x/system.scale)).numpy()
    un = u/system.limit
    features = np.concatenate((z, un, (un[:, :, None]*z[:, None, :]).reshape(count, -1)), -1)
    return features, target, x, u


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args(); args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    saved = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    cfg = saved['config']; system = System('damping')
    try:
        model = Moments(system, cfg['latent'], cfg['rank'], cfg.get('cov_floor', 1e-10))
        model.load_state_dict(saved['model']); model.eval()
        snapshot = copy.deepcopy(model.state_dict())
        train = collect(model, system, 2048, 128, 140001, cfg['sigma'])
        val = collect(model, system, 256, 2048, 140002, cfg['sigma'])
        X, Y = train[:2]; V, T = val[:2]
        scale = np.maximum(np.std(X, axis=0), 1e-6)
        D = X/scale
        rows, fits = [], []
        old = np.concatenate((model.net.lA.weight.detach().numpy(), model.net.lB0.weight.detach().numpy(),
                              model.net.lBbilinear.weight.detach().numpy()), axis=1).T
        old_error = dict(physical_mean_rmse=float(np.sqrt(np.mean((V@old-T)[:, :2]**2))),
                         lifted_mean_rmse=float(np.sqrt(np.mean((V@old-T)**2))))
        for ridge in [1e-10, 1e-8, 1e-6, 1e-4, 1e-2]:
            W = np.linalg.solve(D.T@D/len(D)+ridge*np.eye(D.shape[1]), D.T@Y/len(D))/scale[:, None]
            error = V@W-T
            rows.append(dict(ridge=ridge, physical_mean_rmse=float(np.sqrt(np.mean(error[:, :2]**2))),
                             lifted_mean_rmse=float(np.sqrt(np.mean(error**2)))))
            fits.append(W)
        chosen = int(np.argmin([r['lifted_mean_rmse'] for r in rows])); W = fits[chosen]
        with torch.no_grad():
            model.net.lA.weight.copy_(torch.from_numpy(W[:model.h].T))
            model.net.lB0.weight.copy_(torch.from_numpy(W[model.h:model.h+1].T))
            model.net.lBbilinear.weight.copy_(torch.from_numpy(W[model.h+1:].T))
        changed = {'net.lA.weight', 'net.lB0.weight', 'net.lBbilinear.weight'}
        assert all(torch.equal(v, snapshot[k]) for k, v in model.state_dict().items() if k not in changed)
        cfg = dict(cfg, mean_refit_parent=str(args.checkpoint), mean_refit_ridge=rows[chosen]['ridge'],
                   mean_refit_domain=dict(angle=[-1.2, 1.2], velocity=[-2, 2], physical_input=[-8, 8]))
        torch.save(dict(model=model.state_dict(), config=cfg, constant_cov=saved['constant_cov']), args.output/'model.pt')
        np.savez_compressed(args.output/'mean_fit_data.npz', train_features=X, train_mean=Y,
                            validation_features=V, validation_mean=T, train_x=train[2], train_u=train[3],
                            validation_x=val[2], validation_u=val[3])
        report = dict(parent_sha256=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
                      train_pairs=2048, train_repeats=128, validation_pairs=256, validation_repeats=2048,
                      train_seed=140001, validation_seed=140002, encoder_and_covariance_unchanged=True,
                      original=old_error, candidates=rows, selected=rows[chosen])
        (args.output/'report.json').write_text(json.dumps(report, indent=2, allow_nan=False))
        print(json.dumps(report, indent=2))
    finally:
        system.close()


if __name__ == '__main__':
    main()
