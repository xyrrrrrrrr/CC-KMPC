"""Train and score covariance heads on frozen lifted transition residuals."""

import argparse
from itertools import product
from pathlib import Path
from time import perf_counter
import json
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from metrics import effective_rank, normal_scores, sample_covariance
from model import JacobianBlockCovHead, ProbKoopmanStage1
from stage1 import (MODES, SEEDS, VAL_SEED, EarlyStopping, common_args, configure,
                    dimensions, load_model, measure, model_path, optimizer_for,
                    stage1_loss, trajectories, transitions, write_json)

FRACTIONS = (.1, .3, 1.)
HEADS = ("Const-Cov", "Diag-MLP", "BlackBox-LRD", "Joint-E2E", "JacBlock-Diag", "JacBlock-LRD")
EFFICIENCY = ("BlackBox-LRD", "JacBlock-Diag", "JacBlock-LRD")
FLOOR = 1e-6
LOG_2PI = math.log(2 * math.pi)


class BlackBoxHead(nn.Module):
    """Diagonal or rank-4-plus-diagonal full-lift covariance model."""

    def __init__(self, h, m, rank):
        super().__init__()
        self.h = h
        self.rank = rank
        self.net = nn.Sequential(nn.Linear(h+m, 64), nn.SiLU(), nn.Linear(64, h*(rank+1)))

    def forward(self, z, u):
        raw = self.net(torch.cat((z, u), dim=-1))
        diagonal = F.softplus(raw[..., :self.h]) + FLOOR
        covariance = torch.diag_embed(diagonal)
        if self.rank:
            factor = raw[..., self.h:].reshape(*z.shape[:-1], self.h, self.rank)
            covariance = covariance + factor @ factor.transpose(-1, -2)
        return covariance


def head_factory(model, name):
    if name.startswith("JacBlock") or name == "Joint-E2E":
        block = "lowrank_diag" if name == "JacBlock-LRD" else "diag"
        return JacobianBlockCovHead(model, block)
    return BlackBoxHead(model.h, model.m, 4 if name == "BlackBox-LRD" else 0)


def covariance_at(name, head, model, z, u, prediction):
    if name == "Const-Cov":
        return head.expand(*z.shape[:-1], model.h, model.h)
    if isinstance(head, JacobianBlockCovHead):
        return head.assemble(*head.components(model, z, u, prediction))
    return head(z, u)


def calc_scores(name, head, model, z, u, prediction, residual, diagnostics=False):
    n, h = model.n, model.h
    if isinstance(head, JacobianBlockCovHead):
        sx, variance, jac = head.components(model, z, u, prediction)
        nll, phys, full, _ = head.scores(residual, sx, variance, jac)
        nll = nll + .5 * h * LOG_2PI
        if diagnostics:
            phys_nll = normal_scores(residual[..., :n], sx)[0]
    else:
        covariance = covariance_at(name, head, model, z, u, prediction)
        nll, full = normal_scores(residual, covariance)
        full = full / h
        if diagnostics:
            phys_nll, phys = normal_scores(residual[..., :n], covariance[..., :n, :n])
            phys = phys / n
    if diagnostics:
        return nll, phys_nll, phys, full
    return nll


@torch.no_grad()
def encode_data(model, dataset, batch):
    x, u, y = dataset
    z = torch.cat([model.lift(item) for item in x.split(batch)])
    prediction = torch.cat([model(zi, ui) for zi, ui in zip(z.split(batch), u.split(batch))])
    residual = torch.cat([model.lift(item) for item in y.split(batch)]) - prediction
    return z, u, prediction, residual


@torch.no_grad()
def initialize_head(head, model, data, maximum=8192):
    """Initialize train-only residual scales, keeping factor gradients nonzero."""
    z, u, p, residual = (item[:maximum] for item in data)
    target = residual
    if isinstance(head, JacobianBlockCovHead):
        jacobian = model.encoder_mean_jacobian(p[..., :model.n])
        physical = residual[..., :model.n]
        high_order = residual[..., model.n:] - (jacobian @ physical.unsqueeze(-1)).squeeze(-1)
        target = torch.cat((physical, high_order), dim=-1)
    mean_square = target.square().mean(0)
    diag = (mean_square - FLOOR).clamp_min(FLOOR)
    last = head.net[-1]
    last.weight[:model.h].mul_(.01)
    last.bias[:model.h].copy_(diag + torch.log(-torch.expm1(-diag)))
    if head.rank:
        last.weight[model.h:].mul_(.01 * mean_square.median().sqrt().item())
        last.bias[model.h:].mul_(.1 * mean_square.median().sqrt().item())


@torch.no_grad()
def evaluate(name, head, model, data, batch_size):
    count = len(data[0])
    acc = torch.zeros(4, dtype=torch.float64, device=data[0].device)
    for block in zip(*(a.split(batch_size) for a in data)):
        scores = calc_scores(name, head, model, *block, diagnostics=True)
        acc += torch.stack([s.sum(dtype=torch.float64) for s in scores])
    values = (acc / count).tolist()
    if not np.isfinite(values).all():
        raise FloatingPointError(f"Nonfinite {name} covariance scores: {values}")
    return dict(zip(("nll", "phys_nll", "nmse_phys", "nmse_full"), values))


@torch.no_grad()
def val_loss(name, head, model, data, batch_size, joint_hp=None):
    count = len(data[0])
    result = torch.zeros((), device=data[0].device)
    generator = torch.Generator(device=data[0].device).manual_seed(VAL_SEED)
    for block in zip(*(a.split(batch_size) for a in data)):
        loss = batch_loss(name, head, model, block, joint_hp, generator)
        result += loss * len(block[0])
    return float(result / count)


def batch_loss(name, head, model, data, joint_hp, generator=None):
    if joint_hp is not None:
        x, u, y = data
        loss, predicted, target = stage1_loss(model, x, u, y, "Damped-VAE", *joint_hp, generator)
        z = model.lift(x)
        return loss + calc_scores(name, head, model, z, u, predicted, target-predicted).mean()
    return calc_scores(name, head, model, *data).mean()


def fit_head(path, kind, fraction, seed, model, data, val, val_trajs, args, joint_hp=None):
    record = path / "metrics.json"
    if record.exists():
        return json.loads(record.read_text())
    start = perf_counter()
    path.mkdir(parents=True, exist_ok=True)
    device = data[0].device
    torch.manual_seed(seed + 1000)
    is_joint = joint_hp is not None
    old = [p.clone() for p in model.parameters()] if not is_joint else []
    n = len(data[0])
    losses = []
    if kind == "Const-Cov":
        head = sample_covariance(data[-1].double()).float()
        head += FLOOR * torch.eye(model.h, device=device)
        learned = 0
        stop_epoch = epoch = 0
        stopped_early = None
    else:
        head = head_factory(model, kind).to(device)
        learned = sum(p.numel() for p in head.parameters())
        if not is_joint:
            initialize_head(head, model, data)
        modules = (head, model) if is_joint else (head,)
        opt = optimizer_for([p for module in modules for p in module.parameters()], device)
        stop = EarlyStopping(opt, args.patience)
        for epoch in range(1, args.epochs_stage2+1):
            head.train()
            model.train(is_joint)
            acc = torch.zeros((), device=device)
            current_lr = opt.param_groups[0]["lr"]
            try:
                for ids in torch.randperm(n, device=device).split(args.batch):
                    loss = batch_loss(kind, head, model, tuple(a[ids] for a in data), joint_hp)
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    opt.step()
                    acc += loss.detach() * len(ids)
                head.eval()
                model.eval()
                validation = val_loss(kind, head, model, val, args.batch, joint_hp)
                row = dict(epoch=epoch, train_loss=float(acc / n), val_loss=validation,
                           lr=current_lr, seconds=perf_counter()-start)
                if not all(np.isfinite(v) for v in row.values()):
                    raise FloatingPointError(repr(row))
            except (RuntimeError, FloatingPointError) as exc:
                write_json(path / "numerical_failure.json", dict(epoch=epoch, error=str(exc), previous=losses))
                raise
            losses.append(row)
            if stop.step(validation, epoch, *modules):
                break
        stop.restore(*modules)
        stop_epoch = stop.epoch
        stopped_early = epoch < args.epochs_stage2
        head.eval()
    model.eval()
    train_enc = encode_data(model, data, args.batch) if is_joint else data
    val_enc = encode_data(model, val, args.batch) if is_joint else val
    train_scores = evaluate(kind, head, model, train_enc, args.batch)
    val_scores = evaluate(kind, head, model, val_enc, args.batch)
    before_after = [float((a - b).abs().max()) for a, b in zip(old, model.parameters())]
    if before_after:
        assert max(before_after) == 0. and all(p.grad is None for p in model.parameters())
    mse = measure(model, val_trajs, "Damped-VAE", encoder_metrics=False)
    matrix_cells = model.h * (model.h + 1) // 2 if kind == "Const-Cov" else learned
    result = dict(variant=kind, fraction=fraction, seed=seed, epochs=epoch, best_epoch=stop_epoch,
                  stopped_early=stopped_early, seconds=perf_counter()-start, parameters=matrix_cells,
                  trainable_cov_parameters=learned, stage1_trainable_parameters=sum(p.numel() for p in model.parameters()) if is_joint else 0,
                  train=train_scores, val=val_scores, mse=mse, transitions=n,
                  gap=val_scores["nll"] - train_scores["nll"],
                  stage1_max_change=max(before_after) if before_after else None)
    torch.save(head if kind == "Const-Cov" else head.state_dict(), path / "head.pt")
    if is_joint:
        torch.save(model.state_dict(), path / "model.pt")
        with torch.no_grad():
            result["effrank"] = effective_rank(model.encode(val_trajs[0].flatten(0, 1))[0])
    write_json(path / "epochs.json", losses)
    write_json(record, result)
    print(path, f"epochs={epoch} val={val_scores['nll']:.5f} time={result['seconds']:.2f}s", flush=True)
    return result


def head_path(root, system, mode, kind, seed, fraction=1.):
    return model_path(root, system, mode, "B", f"{kind}_{seed}_{fraction:g}")


def fit_stage2(args, system, mode, device):
    root = args.output
    seeds = SEEDS[:1] if args.smoke else SEEDS
    selection = json.loads(model_path(root, system, mode, "A", "selection.json").read_text())
    train = trajectories(root, system, "train", device)
    val_trajs = trajectories(root, system, "val", device)
    val = transitions(val_trajs)
    for seed in seeds:
        rng = np.random.default_rng(np.random.SeedSequence([2026120309, seed]))
        order = torch.as_tensor(rng.permutation(len(train[0])), device=device)
        raw = transitions(tuple(a[order] for a in train))
        path = model_path(root, system, mode, "A", f"Damped-VAE_{seed}")
        model = load_model(path, system, mode, device)
        train_encoded = encode_data(model, raw, args.batch)
        val_encoded = encode_data(model, val, args.batch)
        for fraction in (1., .1, .3):
            for kind in HEADS if fraction == 1. else EFFICIENCY:
                target = head_path(root, system, mode, kind, seed, fraction)
                if kind == "Joint-E2E":
                    torch.manual_seed(seed)
                    joint = ProbKoopmanStage1(*dimensions(system), mode).to(device)
                    fit_head(target, kind, fraction, seed, joint, raw, val, val_trajs, args,
                             (selection["damping"], selection["kl"], 0.))
                    continue
                n = max(1, int(len(order) * fraction)) * train[1].shape[1]
                fit_head(target, kind, fraction, seed, model, tuple(a[:n] for a in train_encoded),
                         val_encoded, val_trajs, args)


def load_head(root, system, mode, kind, seed, model):
    folder = head_path(root, system, mode, kind, seed)
    ready = torch.load(folder / "head.pt", map_location="cpu", weights_only=True)
    if kind == "Const-Cov":
        return ready.double()
    head = head_factory(model, kind).double()
    head.load_state_dict(ready)
    return head.eval().requires_grad_(False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    common_args(parser)
    parser.add_argument("--epochs-stage2", type=int, default=40)
    args = parser.parse_args()
    device = configure(args)
    if args.smoke:
        args.epochs_stage2 = 2
    for mode in MODES if args.mode == "both" else (args.mode,):
        fit_stage2(args, args.system, mode, device)


if __name__ == "__main__":
    main()
