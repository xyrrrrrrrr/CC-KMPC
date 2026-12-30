"""Stage I grid, regularization tuning, and paired three-seed ablations."""

import argparse
from itertools import product
from pathlib import Path
from time import perf_counter
import json
import os

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from data import SYSTEMS, NOISES, TRAIN_NOISE, archive
from metrics import effective_rank, forecast_mse, noise_amplification, rollout_mean
from model import ProbKoopmanStage1

MODES = ("bilinear", "control-lifted")
SEEDS = (2, 17, 53)
DAMP_WEIGHTS = (.005, .02, .1, .5, 1.)
KL_WEIGHTS = (1e-5, 1e-4, 1e-3)
L2_WEIGHTS = (1e-5, 1e-4, 1e-3, 1e-2)
ABLATION = ("Det-Base", "Det-L2", "NoRecon-Damped", "Plain-VAE", "Damped-VAE")
TEST_HORIZONS = (1, 5, 10, 15)
VAL_SEED = 2026120308


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(obj, allow_nan=False, indent=2), encoding="utf-8")
    temp.replace(path)


def trajectories(root, system, split, device, sigma=TRAIN_NOISE):
    with np.load(archive(root, system, split, sigma)) as file:
        return tuple(torch.from_numpy(file[key]).to(device) for key in ("x", "u"))


def transitions(data):
    x, u = data
    return (x[:, :-1].reshape(-1, x.shape[-1]), u.flatten(0, 1), x[:, 1:].reshape(-1, x.shape[-1]))


def dimensions(system):
    return (2, 1) if system == "pendulum" else (14, 7)


def stage1_loss(model, x, u, y, variant, damping, kl_weight, l2, generator=None):
    mean, logvar = model.encode(x)
    z = torch.cat((x, mean), dim=-1)
    predicted = model(z, u)
    target = model.lift(y)
    loss = (predicted - target).square().sum(-1).mean()
    if variant == "Det-Base":
        return loss, predicted, target
    if variant == "Det-L2":
        return loss + l2 * model.damping(z, u, torch.zeros_like(logvar)), predicted, target
    if damping:
        loss = loss + damping * model.damping(z, u, logvar)
    if variant != "NoRecon-Damped":
        perturb = torch.randn(mean.shape, device=x.device, dtype=x.dtype, generator=generator)
        reconstructed = model.decoder(mean + (.5 * logvar).exp() * perturb)
        loss = loss + (reconstructed - x).square().sum(-1).mean()
    kl = .5 * (mean.square() + logvar.exp() - logvar - 1).sum(-1).mean()
    return loss + kl_weight * kl, predicted, target


def model_path(root, system, mode, stage, label):
    return root / "runs" / system / mode / stage / label


def sweep_label(damping, kl):
    return f"d{damping:g}_kl{kl:g}"


def optimizer_for(params, device):
    return torch.optim.Adam(params, lr=1e-3, fused=(device.type == "cuda"))


class EarlyStopping:
    """Save the minimum validation loss and reduce Adam LR on a plateau."""

    def __init__(self, optimizer, patience):
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, factor=.5, patience=max(2, patience // 3),
            threshold=.001, threshold_mode="abs", min_lr=1e-5)
        self.patience = patience
        self.best = float("inf")
        self.reference = float("inf")
        self.last_change = 0
        self.epoch = 0
        self.state = None

    def step(self, value, epoch, *modules):
        self.scheduler.step(value)
        if value < self.best:
            self.best = value
            self.epoch = epoch
            self.state = [{name: parameter.detach().cpu().clone() for name, parameter in model.state_dict().items()}
                          for model in modules]
        tolerance = .001 * max(abs(self.reference), .001)
        if not np.isfinite(self.reference) or self.reference - value > tolerance:
            self.reference, self.last_change = value, epoch
        return epoch - self.last_change >= self.patience

    def restore(self, *modules):
        for module, state in zip(modules, self.state):
            module.load_state_dict(state)


@torch.no_grad()
def measure(model, data, variant, encoder_metrics=True):
    x, u = data
    mse = forecast_mse(rollout_mean(model, x[:, 0], u)[:, 1:, :model.n], x[:, 1:])
    result = {f"mse_{i}": float(mse[i-1]) for i in TEST_HORIZONS}
    if not encoder_metrics:
        return result
    states = x.flatten(0, 1)
    mean, logvar = model.encode(states)
    result.update(effrank=effective_rank(mean),
                  observable_variance=float(mean.var(0, unbiased=True).sum()),
                  nar=noise_amplification(model, states),
                  jac=float(torch.cat([model.encoder_mean_jacobian(s).norm(dim=(-2, -1))
                                       for s in states.split(2048)]).mean()),
                  spectral=float(torch.linalg.eigvals(model.transition.weight.double()).abs().max()),
                  op_norm=float(torch.linalg.matrix_norm(model.transition.weight[:, model.n:].double(), ord=2)),
                  sigma=float((.5 * logvar).exp().mean()) if variant not in ABLATION[:2] else None,
                  recon_mse=float((model.decoder(mean) - states).square().mean())
                  if variant in ("Damped-VAE", "Plain-VAE") else None)
    if not all(np.isfinite(v) for v in result.values() if v is not None):
        raise FloatingPointError(f"Nonfinite representation diagnostics: {result}")
    return result


def fit(path, system, mode, variant, seed, damping, kl, l2, data, validation, args):
    benchmark = path / "metrics.json"
    if benchmark.exists():
        return json.loads(benchmark.read_text())
    path.mkdir(parents=True, exist_ok=True)
    train, val = transitions(data), transitions(validation)
    device = train[0].device
    torch.manual_seed(seed)
    model = ProbKoopmanStage1(*dimensions(system), mode).to(device)
    opt = optimizer_for(model.parameters(), device)
    stop = EarlyStopping(opt, args.patience)
    losses = []
    start = perf_counter()
    epochs = args.epochs_stage1
    for epoch in range(1, epochs+1):
        model.train()
        sums = torch.zeros((), device=device)
        lr = opt.param_groups[0]["lr"]
        for ids in torch.randperm(len(train[0]), device=device).split(args.batch):
            loss, *_ = stage1_loss(model, *(t[ids] for t in train), variant, damping, kl, l2)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sums += loss.detach() * len(ids)
        model.eval()
        with torch.no_grad():
            val_sum = torch.zeros((), device=device)
            generator = torch.Generator(device=device).manual_seed(VAL_SEED)
            for batch in zip(*(t.split(args.batch) for t in val)):
                loss, *_ = stage1_loss(model, *batch, variant, damping, kl, l2, generator)
                val_sum += loss * len(batch[0])
            metrics = dict(epoch=epoch, lr=lr, loss=float(sums / len(train[0])),
                           val_loss=float(val_sum / len(val[0])), seconds=perf_counter()-start)
        if not np.isfinite([metrics["loss"], metrics["val_loss"]]).all():
            write_json(path / "numerical_failure.json", dict(epoch=epoch, values=repr(metrics)))
            raise FloatingPointError(f"Nonfinite training or validation loss at {path}, epoch {epoch}")
        losses.append(metrics)
        if stop.step(metrics["val_loss"], epoch, model):
            break
    stop.restore(model)
    seconds = perf_counter() - start
    metrics = dict(system=system, mode=mode, variant=variant, seed=seed,
                   damping=damping, kl=kl, l2=l2, seconds=seconds, epochs=epoch, best_epoch=stop.epoch,
                   converged=epoch < epochs, val_loss=stop.best, val=measure(model, validation, variant))
    torch.save(model.state_dict(), path / "model.pt")
    write_json(path / "epochs.json", losses)
    write_json(benchmark, metrics)
    print(path, f"epochs={epoch} best={stop.epoch} seconds={seconds:.2f}",
          f"val 10-step={metrics['val']['mse_10']:.6g}", flush=True)
    return metrics


def select_pareto(rows):
    """Minimize maximum log regret relative to the validation-grid ideal."""
    objectives = np.array([[r["val"][key] for key in ("mse_1", "mse_10", "mse_15", "nar")] +
                           [1. / max(r["val"]["effrank"], 1e-12)] for r in rows])
    dominated = (np.all(objectives[:, None] <= objectives[None, :], axis=-1) &
                 np.any(objectives[:, None] < objectives[None, :], axis=-1)).any(axis=0)
    regret = np.log(np.maximum(objectives, 1e-30) / np.maximum(objectives.min(0), 1e-30))
    ids = np.flatnonzero(~dominated)
    best = min(ids, key=lambda i: (regret[i].max(), regret[i].mean()))
    return int(best), ids.tolist(), regret.max(1).tolist()


def fit_stage1(args, system, mode, device):
    root = args.output
    train = trajectories(root, system, "train", device)
    val = trajectories(root, system, "val", device)
    path = model_path(root, system, mode, "A", "selection.json")
    damp_grid = (.02, .5) if args.smoke else DAMP_WEIGHTS
    kl_grid = (1e-4,) if args.smoke else KL_WEIGHTS
    l2_grid = (1e-4, 1e-3) if args.smoke else L2_WEIGHTS
    seeds = SEEDS[:1] if args.smoke else SEEDS
    sweep = []
    for damping, kl in product(damp_grid, kl_grid):
        target = model_path(root, system, mode, "A_grid", sweep_label(damping, kl))
        sweep.append(fit(target, system, mode, "Damped-VAE", seeds[0], damping, kl, 0., train, val, args))
    best, frontier, regret = select_pareto(sweep)
    damping, kl = sweep[best]["damping"], sweep[best]["kl"]
    tuning = []
    for l2 in l2_grid:
        target = model_path(root, system, mode, "A_L2", f"l2_{l2:g}")
        tuning.append(fit(target, system, mode, "Det-L2", seeds[0], 0., 0., l2, train, val, args))
    l2 = min(tuning, key=lambda run: run["val"]["mse_10"])["l2"]
    write_json(path, dict(damping=damping, kl=kl, l2=l2, row=best, frontier=frontier,
                          max_log_regret=regret, sweep=sweep, l2_tuning=tuning))
    tests = {sigma: trajectories(root, system, "test", device, sigma) for sigma in NOISES}
    for variant, seed in product(ABLATION, seeds):
        target = model_path(root, system, mode, "A", f"{variant}_{seed}")
        d = damping if variant in ("NoRecon-Damped", "Damped-VAE") else 0.
        k = 0. if variant in ABLATION[:2] else kl
        weight = l2 if variant == "Det-L2" else 0.
        cached = None
        if seed == seeds[0] and variant == "Damped-VAE":
            cached = model_path(root, system, mode, "A_grid", sweep_label(damping, kl))
        if seed == seeds[0] and variant == "Det-L2":
            cached = model_path(root, system, mode, "A_L2", f"l2_{l2:g}")
        if cached is not None and not (target / "metrics.json").exists():
            target.mkdir(parents=True, exist_ok=True)
            for filename in ("model.pt", "metrics.json", "epochs.json"):
                if not (target / filename).exists():
                    os.link(cached / filename, target / filename)
        training = fit(target, system, mode, variant, seed, d, k, weight, train, val, args)
        if not (target / "test.json").exists():
            model = load_model(target, system, mode, device)
            result = {str(sigma): measure(model, dataset, variant, encoder_metrics=sigma in (0., TRAIN_NOISE))
                      for sigma, dataset in tests.items()}
            write_json(target / "test.json", dict(training=training, tests=result))


def load_model(path, system, mode, device):
    model = ProbKoopmanStage1(*dimensions(system), mode).to(device)
    model.load_state_dict(torch.load(path / "model.pt", map_location=device, weights_only=True))
    return model.eval().requires_grad_(False)


def common_args(parser):
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--system", choices=SYSTEMS, required=True)
    parser.add_argument("--mode", choices=(*MODES, "both"), default="both")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch", type=int, default=8192)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--smoke", action="store_true")


def configure(args):
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    if args.device.startswith("cuda"):
        torch.cuda.set_device(args.device)
    device = torch.device(args.device)
    if args.smoke:
        args.batch = 64
        args.patience = 2
    return device


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    common_args(parser)
    parser.add_argument("--epochs-stage1", type=int, default=64)
    args = parser.parse_args()
    device = configure(args)
    if args.smoke:
        args.epochs_stage1 = 2
    for mode in MODES if args.mode == "both" else (args.mode,):
        fit_stage1(args, args.system, mode, device)


if __name__ == "__main__":
    main()
