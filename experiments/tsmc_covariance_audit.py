"""Independent repeated-transition audit in the frozen learned coordinates."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from tsmc_moments import Moments, System, collect_pairs, sample_cov


def correlation(cov):
    std = cov.diagonal(dim1=-2, dim2=-1).clamp_min(1e-12).sqrt()
    return cov / (std.unsqueeze(-1)*std.unsqueeze(-2))


def errors(pred, truth, n):
    def relative(a, b):
        return float((a-b).norm()/b.norm().clamp_min(1e-12))
    p, t = pred[..., n:, n:], truth[..., n:, n:]
    mask = ~torch.eye(t.shape[-1], dtype=torch.bool)
    return dict(learned_covariance_relative_error=relative(p, t),
                learned_variance_relative_error=relative(p.diagonal(dim1=-2, dim2=-1), t.diagonal(dim1=-2, dim2=-1)),
                learned_offdiagonal_relative_error=relative(p[..., mask], t[..., mask]),
                physical_learned_cross_relative_error=relative(pred[..., :n, n:], truth[..., :n, n:]),
                learned_correlation_rmse=float((correlation(p)[..., mask]-correlation(t)[..., mask]).square().mean().sqrt()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--pairs', type=int, default=128)
    parser.add_argument('--repeats', type=int, default=2048)
    args = parser.parse_args()
    if args.repeats < 4 or args.pairs < 2:
        parser.error('Need repeats >= 4 and pairs >= 2')
    torch.set_num_threads(1)
    saved = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    cfg = saved['config']; system = System('damping')
    model = Moments(system, cfg['latent'], cfg['rank'], cfg.get('cov_floor', 1e-10))
    model.load_state_dict(saved['model']); model.eval()
    args.output.mkdir(parents=True, exist_ok=False)
    try:
        x, u, y = collect_pairs(system, args.pairs, args.repeats, cfg['sigma'], cfg['seed']+40000)
        with torch.no_grad():
            z = model.lift(x); lifted = model.lift(y)
            truth = sample_cov(lifted); pred = model.covariance(z, u)
            constant = saved['constant_cov'].expand_as(truth)
            half = args.repeats//2
            split_a, split_b = sample_cov(lifted[:, :half]), sample_cov(lifted[:, half:])
            learned = truth[:, system.n:, system.n:]
            report = dict(checkpoint=str(args.checkpoint), pairs=args.pairs, repeats=args.repeats,
                learned_head=errors(pred, truth, system.n),
                constant_training_covariance=errors(constant, truth, system.n),
                independent_half_sample_disagreement=errors(split_a, split_b, system.n),
                learned_covariance_variation_across_conditions=float((learned-learned.mean(0)).norm()/learned.norm()),
                physical_noise_covariance_expected=(cfg['sigma']**2*np.diag(system.scale**2)).tolist(),
                noise_bound=float(np.sqrt(3)*cfg['sigma']*np.linalg.norm(system.scale)))
            # Audit raw injected noise, not centered lifted model residuals.
            nominal = np.stack([a + system.env.dt*system.env.single_pendulum(a, 0., float(b[0]))
                                for a, b in zip(x.numpy()*system.scale, u.numpy()*system.limit)])
            noise = y.numpy()*system.scale - nominal[:, None, :]
            report['empirical_noise_mean'] = noise.mean(axis=(0, 1)).tolist()
            report['empirical_noise_covariance'] = np.cov(noise.reshape(-1, system.n).T).tolist()
            report['max_observed_noise_norm'] = float(np.linalg.norm(noise, axis=-1).max())
            report['next_state_outside_operating_box_fraction'] = float((np.abs(y.numpy())>1).any(-1).mean())
            assert report['max_observed_noise_norm'] <= report['noise_bound']+1e-10
            (args.output/'audit.json').write_text(json.dumps(report, indent=2, allow_nan=False))
            np.savez_compressed(args.output/'conditional_covariances.npz', x=x.numpy(), u=u.numpy(),
                                empirical=truth.numpy(), predicted=pred.numpy(), constant=constant.numpy())
            print(json.dumps(report, indent=2))
    finally:
        system.close()


if __name__ == '__main__':
    main()
