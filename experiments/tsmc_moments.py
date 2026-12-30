"""Sections III-IV: deterministic lifting and separately calibrated process moments.

Run from RDKRC2: python experiments/tsmc_moments.py --output results/tsmc_moments
Existing historical training/checkpoints are intentionally left untouched.
"""
import argparse
import copy
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from rkvae import System, make_net


class Moments(nn.Module):
    def __init__(self, system, latent=8, rank=3, cov_floor=1e-5):
        super().__init__()
        self.n, self.h, self.rank = system.n, system.n + latent, rank
        self.cov_floor = float(cov_floor)
        self.register_buffer('cov_scale', torch.ones(self.h, dtype=torch.float64))
        self.net = make_net(dict(n=system.n, m=system.m, latent=latent,
                                activation='tanh', input_scale=system.limit.tolist()), 'cpu')
        self.cov_head = nn.Sequential(nn.Linear(self.h + system.m, 64), nn.Tanh(),
                                     nn.Linear(64, self.h * (rank + 1))).double()
        with torch.no_grad():
            self.cov_head[-1].weight.mul_(0.01)
            self.cov_head[-1].bias.zero_()
            self.cov_head[-1].bias[self.h * rank:].fill_(-9.)

    def encode(self, x):
        mean, logvar, _ = self.net.encode_only(x)
        origin = self.net.encode_only(torch.zeros_like(x))[0]
        return mean - origin, logvar

    def lift(self, x):
        return torch.cat((x, self.encode(x)[0]), -1)

    def mean(self, z, u, mode):
        return self.net.predict(z, u, mode)

    def covariance(self, z, u):
        raw = self.cov_head(torch.cat((z, u), -1))
        factor = raw[..., :self.h*self.rank].reshape(*z.shape[:-1], self.h, self.rank)
        diag = torch.nn.functional.softplus(raw[..., self.h*self.rank:]) + 1e-8
        raw_cov = factor @ factor.transpose(-1, -2) + torch.diag_embed(diag)
        return raw_cov * self.cov_scale[:, None] * self.cov_scale[None, :] + torch.eye(self.h, dtype=z.dtype, device=z.device)*self.cov_floor

    def covariance_factors(self, z: torch.Tensor, u: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return F and d representing the process covariance F F^T + diag(d)."""
        raw = self.cov_head(torch.cat((z, u), dim=-1))
        split = self.h * self.rank
        factor = raw[..., :split].reshape(*z.shape[:-1], self.h, self.rank)
        diagonal = torch.nn.functional.softplus(raw[..., split:]) + 1e-8
        return factor * self.cov_scale[:, None], diagonal * self.cov_scale.square() + self.cov_floor

    def set_training_stage(self, stage: int) -> None:
        """Clear stale gradients and enable only the parameters for this stage."""
        if stage not in (1, 2):
            raise ValueError("Training stage must be 1 or 2")
        self.zero_grad(set_to_none=True)
        self.net.requires_grad_(stage == 1)
        self.cov_head.requires_grad_(stage == 2)


def sample_cov(z):
    centered = z - z.mean(-2, keepdim=True)
    return centered.transpose(-1, -2) @ centered / (z.shape[-2] - 1)


def cov_score(pred, target):
    chol = torch.linalg.cholesky(pred)
    return .5 * (torch.cholesky_solve(target, chol).diagonal(dim1=-2, dim2=-1).sum(-1)
                 + 2 * chol.diagonal(dim1=-2, dim2=-1).log().sum(-1)).mean()


def transition(system, x, u, sigma, rng):
    # Bounded iid noise, normalized-coordinate standard deviation sigma.
    # Euler discretization preserves the manuscript's exact input-affine form.
    nominal = x + system.env.dt * system.env.single_pendulum(x, 0., float(u[0]))
    return system.set(nominal + rng.uniform(-np.sqrt(3), np.sqrt(3), system.n)
                      * sigma * system.scale).copy()


def collect_pairs(system, count, repeats, sigma, seed):
    rng = np.random.default_rng(seed)
    x, u, y = [], [], []
    for index in range(count):
        state = system.reset(rng, broad=True).copy()
        control = np.array([float(index % 2)])  # manuscript Ubar = {0, e1}
        samples = [system.norm(transition(system, state, control, sigma, rng))
                   for _ in range(repeats)]
        x.append(system.norm(state)); u.append(control / system.limit); y.append(samples)
    return tuple(torch.tensor(np.asarray(a), dtype=torch.float64) for a in (x, u, y))


def train(model, data, args, validation):
    x, u, y = data
    model.set_training_stage(1)
    optimizer = torch.optim.Adam(model.net.parameters(), lr=1e-3)
    history = []
    for epoch in range(args.epochs):
        values = []
        for ids in torch.randperm(len(x)).split(args.batch):
            mean, lv = model.encode(x[ids])
            auxiliary = mean if args.deterministic else mean + torch.randn_like(mean)*(.5*lv).exp()
            rec = (model.net.decode(auxiliary)-x[ids]).square().mean()
            kl = .5*(mean.square()+lv.exp()-1-lv).sum(-1).mean()
            z, targets = model.lift(x[ids]), model.lift(y[ids])
            predicted = model.mean(z, u[ids], args.mode)
            dyn = (predicted-targets[:, 0]).square().mean()
            empirical_mean = (predicted-targets.mean(1)).square().mean()
            loss = rec + dyn + empirical_mean + (0 if args.deterministic else args.beta)*kl
            optimizer.zero_grad(); loss.backward(); optimizer.step()
            values.append(loss.item())
        history.append(dict(stage=1, epoch=epoch+1, loss=float(np.mean(values))))
    # Freeze ALL representation/mean parameters before forming covariance targets.
    model.set_training_stage(2)
    with torch.no_grad():
        z = model.lift(x)
        target = sample_cov(model.lift(y))
        model.cov_scale.copy_(target.mean(0).diagonal().clamp_min(1e-10).sqrt())
        model.cov_head[-1].bias[model.h * model.rank:].fill_(0.)
    snapshot = {k: v.clone() for k, v in model.net.state_dict().items()}
    optimizer = torch.optim.Adam(model.cov_head.parameters(), lr=1e-3)
    with torch.no_grad():
        vx, vu, vy = validation
        vz = model.lift(vx)
        vtarget = torch.cat([sample_cov(model.lift(chunk)) for chunk in vy.split(32)])
    best_error, best_head = float('inf'), None
    for epoch in range(args.cov_epochs):
        for group in optimizer.param_groups:
            group['lr'] = 1e-3 if epoch < args.cov_epochs*.6 else 1e-4
        values = []
        for ids in torch.randperm(len(x)).split(args.batch):
            loss = cov_score(model.covariance(z[ids], u[ids]), target[ids])
            optimizer.zero_grad(); loss.backward(); optimizer.step()
            values.append(loss.item())
        record = dict(stage=2, epoch=epoch+1, loss=float(np.mean(values)))
        if (epoch+1) % args.cov_eval_every == 0 or epoch+1 == args.cov_epochs:
            with torch.no_grad():
                vcov = model.covariance(vz, vu)
                error = float((vcov[:, model.n:, model.n:]-vtarget[:, model.n:, model.n:]).norm()
                              / vtarget[:, model.n:, model.n:].norm().clamp_min(1e-12))
                record['validation_learned_covariance_relative_error'] = error
                if error < best_error:
                    best_error = error
                    best_head = copy.deepcopy(model.cov_head.state_dict())
                    model.selected_cov_epoch = epoch+1
        history.append(record)
    model.cov_head.load_state_dict(best_head)
    assert all(torch.equal(v, snapshot[k]) for k, v in model.net.state_dict().items())
    return history, target.mean(0)


def metrics(pred_mean, pred_cov, targets, n):
    truth_mean, truth_cov = targets.mean(1), sample_cov(targets)
    diff = pred_cov-truth_cov
    return dict(mean_rmse_normalized=float((pred_mean[..., :n]-truth_mean[..., :n]).square().mean().sqrt()),
                covariance_relative_frobenius=float(diff.norm()/truth_cov.norm().clamp_min(1e-12)),
                physical_covariance_relative_frobenius=float(diff[..., :n, :n].norm()/truth_cov[..., :n, :n].norm().clamp_min(1e-12)),
                centered_covariance_score=float(cov_score(pred_cov, truth_cov)))


def evaluate(model, data, constant, args):
    x, u, y = data
    with torch.no_grad():
        z, targets = model.lift(x), model.lift(y)
        mean, cov = model.mean(z, u, args.mode), model.covariance(z, u)
        result = {}
        for name, prediction in [('learned', cov), ('constant_train_cov', constant.expand_as(cov)+torch.eye(model.h)*1e-8),
                                 ('constant_same_floor', constant.expand_as(cov)+torch.eye(model.h)*model.cov_floor),
                                 ('diagonal_of_learned', torch.diag_embed(cov.diagonal(dim1=-2, dim2=-1)))]:
            result[name] = metrics(mean, prediction, targets, model.n)
    return result


def rollout(model, system, args):
    rng = np.random.default_rng(args.seed + 30000)
    all_means, all_covs, all_targets = [], [], []
    for _ in range(args.rollout_pairs):
        initial = system.reset(rng, broad=True).copy()
        controls = rng.uniform(-system.limit, system.limit, (args.horizon, system.m))
        states = np.repeat(initial[None], args.repeats, axis=0)
        z = model.lift(torch.tensor(system.norm(initial), dtype=torch.float64)).detach()
        covariance = torch.zeros(model.h, model.h, dtype=torch.float64)
        means, covs, targets = [], [], []
        mode = getattr(args, "rollout_mode", "open_loop")
        preview = None
        if mode != "open_loop":
            from tsmc_koopman_kalman import RefinementConfig, rollout_moments

            normalized = z.new_tensor(controls / system.limit)
            config = RefinementConfig(rollout_mode=mode,
                                      pseudo_observation_variance=getattr(args, "pseudo_observation_variance", .01))
            preview = rollout_moments(z, len(controls), lambda k, state: normalized[k],
                                      lambda state, u: model.mean(state, u, args.mode),
                                      model.covariance_factors, config)
        for step, control in enumerate(controls):
            if preview is None:
                u = torch.tensor(control/system.limit, dtype=torch.float64)
                jacobian = torch.autograd.functional.jacobian(lambda a: model.mean(a, u, args.mode), z)
            with torch.no_grad():
                if preview is None:
                    covariance = jacobian @ covariance @ jacobian.T + model.covariance(z, u)
                    z = model.mean(z, u, args.mode)
                else:
                    z, covariance = preview.mean[step + 1], preview.covariance[step + 1]
                states = np.stack([transition(system, state, control, args.sigma, rng) for state in states])
                targets.append(model.lift(torch.tensor(system.norm(states), dtype=torch.float64)))
                means.append(z.clone()); covs.append(covariance.clone())
        all_means.append(torch.stack(means)); all_covs.append(torch.stack(covs)); all_targets.append(torch.stack(targets))
    means, covs, targets = map(torch.stack, (all_means, all_covs, all_targets))
    scores = [dict(horizon=k+1, **metrics(means[:, k], covs[:, k], targets[:, k], system.n)) for k in range(args.horizon)]
    return scores, dict(mean=means.numpy(), covariance=covs.numpy(), samples=targets.numpy())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--mode', choices=['bilinear', 'lifted'], default='bilinear')
    p.add_argument('--seed', type=int, default=1)
    p.add_argument('--pairs', type=int, default=256)
    p.add_argument('--test-pairs', type=int, default=128)
    p.add_argument('--repeats', type=int, default=128)
    p.add_argument('--validation-pairs', type=int, default=64)
    p.add_argument('--validation-repeats', type=int, default=2048)
    p.add_argument('--test-repeats', type=int, default=2048)
    p.add_argument('--epochs', type=int, default=100)
    p.add_argument('--cov-epochs', type=int, default=6000)
    p.add_argument('--cov-eval-every', type=int, default=100)
    p.add_argument('--batch', type=int, default=64)
    p.add_argument('--latent', type=int, default=8)
    p.add_argument('--rank', type=int, default=3)
    p.add_argument('--sigma', type=float, default=.02)
    p.add_argument('--beta', type=float, default=.001)
    p.add_argument('--cov-floor', type=float, default=1e-5,
                   help='Absolute floor in normalized lifted coordinates; validated at sigma=.02')
    p.add_argument('--horizon', type=int, default=15)
    p.add_argument('--rollout-pairs', type=int, default=16)
    p.add_argument('--deterministic', action='store_true')
    p.add_argument('--rollout-mode', choices=['open_loop', 'koopman_kalman'], default='open_loop')
    p.add_argument('--pseudo-observation-variance', type=float, default=.01)
    args = p.parse_args()
    if min(args.pairs, args.test_pairs, args.epochs, args.cov_epochs, args.batch,
           args.latent, args.horizon, args.rollout_pairs, args.validation_pairs, args.cov_eval_every) < 1 or min(args.repeats, args.validation_repeats, args.test_repeats) < 2 or args.rank < 0 or args.sigma < 0 or args.cov_floor <= 0:
        p.error('Positive sizes/epochs and repeats >= 2, rank/sigma >= 0 required')
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1); torch.manual_seed(args.seed)
    system = System('damping')
    try:
        model = Moments(system, args.latent, args.rank, args.cov_floor)
        training = collect_pairs(system, args.pairs, args.repeats, args.sigma, args.seed+10000)
        validation = collect_pairs(system, args.validation_pairs, args.validation_repeats, args.sigma, args.seed+50000)
        history, constant = train(model, training, args, validation)
        testing = collect_pairs(system, args.test_pairs, args.test_repeats, args.sigma, args.seed+20000)
        config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
        if args.rollout_mode == "open_loop" and args.pseudo_observation_variance == .01:
            config.pop("rollout_mode")
            config.pop("pseudo_observation_variance")
        torch.save(dict(model=model.state_dict(), config=config, constant_cov=constant), args.output/'model.pt')
        multi, arrays = rollout(model, system, args)
        report = dict(config=config, training_history=history, one_step=evaluate(model, testing, constant, args),
                      rollout=multi, noise='iid uniform, normalized standard deviation sigma',
                      stage2_frozen_verified=True, selected_cov_epoch=model.selected_cov_epoch,
                      selection='minimum independent validation learned-coordinate covariance error',
                      torch_version=torch.__version__)
        (args.output/'metrics.json').write_text(json.dumps(report, indent=2, allow_nan=False))
        np.savez_compressed(args.output/'rollout.npz', **arrays)
        np.savez_compressed(args.output/'data.npz', **{f'{split}_{key}': value.numpy()
                           for split, data in [('train', training), ('validation', validation), ('test', testing)]
                           for key, value in zip(('x', 'u', 'y'), data)})
        print(json.dumps(report['one_step'], indent=2))
    finally:
        system.close()


if __name__ == '__main__':
    main()
