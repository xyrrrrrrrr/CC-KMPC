"""Experiments C, D, and E on held-out open-loop Monte Carlo samples."""

import argparse
from itertools import product
from pathlib import Path
from time import perf_counter
import json
import math

import numpy as np
import torch

from data import HORIZON, NOISES, SYSTEMS, TRAIN_NOISE
from metrics import (matrix_alignment, pearson_blocks, predictive_scores, rollout_mean,
                     sample_covariance, summary)
from model import JacobianBlockCovHead
from stage1 import MODES, SEEDS, load_model, model_path, trajectories, transitions, write_json
from stage2 import covariance_at, head_path, load_head

MOMENT_HEADS = ("Const-Cov", "BlackBox-LRD", "JacBlock-Diag", "JacBlock-LRD")
HORIZONS = (1, 3, 5, 8, 10, 15)


def batched_checkpoint(root, system, mode, seed):
    path = model_path(root, system, mode, "A", f"Damped-VAE_{seed}")
    return load_model(path, system, mode, torch.device("cpu")).double()


def choose_seed(root, system, mode, seeds):
    """Use one validation-selected Stage I checkpoint for every head in C/D/E."""
    losses = [json.loads((model_path(root, system, mode, "A", f"Damped-VAE_{s}") /
                           "metrics.json").read_text())["val"] for s in seeds]
    return min(zip(seeds, losses), key=lambda row: (row[1]["mse_10"], row[1]["mse_1"]))[0]


def read_arrays(path, names):
    with np.load(path) as file:
        return [torch.from_numpy(file[key]).double() for key in names]


def trace(matrix):
    return matrix.diagonal(dim1=-2, dim2=-1).sum(-1)


def trace_ratios(variance, total):
    return dict(pair_mean=float((variance / total).mean()), pooled=float(variance.sum() / total.sum()))


@torch.no_grad()
def causal_audit(root, system, model, heads):
    path = root / "data" / f"{system}_mc_C.npz"
    x, u, samples, indices = read_arrays(path, ("x", "u", "samples", "indices"))
    n = model.n
    z = model.lift(x)
    predictor = model(z, u)
    features = torch.cat([model.lift(s) for s in samples.split(25)])
    exact_mean = features.mean(1)
    bias = exact_mean - predictor
    cov_noise = sample_covariance(features)
    cov_total = cov_noise + bias[..., :, None] * bias[..., None, :]
    J = model.encoder_mean_jacobian(predictor[:, :n])
    full_J = torch.cat((torch.eye(n).to(x).expand(len(x), -1, -1), J), dim=-2)
    first_order = TRAIN_NOISE**2 * (full_J @ full_J.transpose(-1, -2))
    cos, fro = matrix_alignment(first_order, cov_noise)

    centered = features - exact_mean[:, None]
    phys, phi = centered[..., :n], centered[..., n:]
    eta = phi - phys @ J.transpose(-1, -2)
    mc_raw = pearson_blocks(phys, phi)
    mc_res = pearson_blocks(phys, eta)
    vx, vu, vy = transitions(trajectories(root, system, "val", torch.device("cpu")))
    data_phys, data_raw, data_res = [], [], []
    for x_val, u_val, y_val in zip(*(t.double().split(2048) for t in (vx, vu, vy))):
        pred = model(model.lift(x_val), u_val)
        error = model.lift(y_val) - pred
        d_x, d_phi = error[..., :n], error[..., n:]
        jac = model.encoder_mean_jacobian(pred[..., :n])
        data_phys.append(d_x)
        data_raw.append(d_phi)
        data_res.append(d_phi - (jac @ d_x[..., :, None]).squeeze(-1))
    data_phys = torch.cat(data_phys)
    val_raw = pearson_blocks(data_phys, torch.cat(data_raw))
    val_res = pearson_blocks(data_phys, torch.cat(data_res))
    out = dict(anchors=len(x), repeats=samples.shape[1], indices=indices.int().tolist(),
               alignment_cos=cos, alignment_rel_fro=fro,
               raw_corr_val=val_raw, residual_corr_val=val_res,
               raw_corr_noise=mc_raw, residual_corr_noise=mc_res,
               noise_share_phys=trace_ratios(trace(cov_noise[:, :n, :n]), trace(cov_total[:, :n, :n])),
               noise_share_full=trace_ratios(trace(cov_noise), trace(cov_total)),
               bias_phys_mse=float(bias[:, :n].square().mean()),
               bias_full_mse=float(bias.square().mean()), heads={})
    for name, head in heads.items():
        sx, diagonal, jphi = head.components(model, z, u, predictor, jacobian=J)
        variance_first = (jphi @ sx * jphi).sum((-1, -2))
        cov = head.assemble(sx, diagonal, jphi)
        out["heads"][name] = dict(first_order_share=float((variance_first / (variance_first+diagonal.sum(-1))).mean()),
                                  rel_fro_noise=matrix_alignment(cov, cov_noise)[1],
                                  rel_fro_total=matrix_alignment(cov, cov_total)[1],
                                  mean_trace=float(trace(cov).mean()))
    return out


def sync_if_timed(x, timed):
    if timed and x.is_cuda:
        torch.cuda.synchronize(x.device)


@torch.no_grad()
def propagate(model, head, name, x0, u, shift=None, timed=False):
    """Fixed-input first-order moment propagation, with batched derivatives."""
    sync_if_timed(x0, timed)
    start = perf_counter()
    mean = rollout_mean(model, x0, u)
    sync_if_timed(x0, timed)
    end_mean = perf_counter()
    old, new = mean[:, :-1], mean[:, 1:]
    Jz = model.predictor_state_jacobian(old, u)
    Jphi = model.encoder_mean_jacobian(new[..., :model.n]) if isinstance(head, JacobianBlockCovHead) else None
    sync_if_timed(x0, timed)
    end_jac = perf_counter()
    if Jphi is None:
        noise = covariance_at(name, head, model, old, u, new)
    else:
        noise = head.assemble(*head.components(model, old, u, new, delta_sigma_v=shift, jacobian=Jphi))
    cov = x0.new_zeros((len(x0), model.h, model.h))
    path = []
    for i in range(u.shape[1]):
        j = Jz[:, i]
        cov = j @ cov @ j.transpose(-1, -2) + noise[:, i]
        cov = .5 * (cov + cov.transpose(-1, -2))
        path.append(cov[:, :model.n, :model.n])
    physical_covariance = torch.stack(path, dim=1)
    physical_mean = new[..., :model.n]
    if not timed:
        return physical_mean, physical_covariance
    sync_if_timed(x0, timed)
    end = perf_counter()
    timing = np.array([end_mean-start, end_jac-end_mean, end-end_jac, end-start])*1000
    return timing


def horizon_audit(root, system, model, heads, shift=False, sigma=TRAIN_NOISE):
    path = root / "data" / f"{system}_mc_horizon_{sigma:g}.npz"
    x0, controls, samples = read_arrays(path, ("x", "u", "samples"))
    horizons = (1, 5) if shift or sigma != TRAIN_NOISE or len(heads) == 1 else HORIZONS
    if shift:
        assert sigma >= TRAIN_NOISE
        shift = (sigma**2 - TRAIN_NOISE**2) * torch.eye(model.n, dtype=x0.dtype)
    else:
        shift = None
    rows = []
    for name, head in heads.items():
        mean, covariance = propagate(model, head, name, x0, controls[:, :max(horizons)], shift)
        for i in horizons:
            stats = predictive_scores(samples[:, :, i-1], mean[:, i-1], covariance[:, i-1])
            stats.update(horizon=i, head=name, sigma=sigma, shifted=shift is not None,
                         anchors=len(x0), repeats=samples.shape[1])
            rows.append(stats)
    return rows


def benchmark(root, system, mode, model, head, device, runs=300):
    """Measure one open-loop sequence at a time, excluding simulator and I/O."""
    x, u = trajectories(root, system, "test", device)
    model = model.float().to(device)
    head = head.float().to(device)
    if device.type == "cuda":
        torch.cuda.set_device(device)
    rows = []
    n_model = sum(p.numel() for p in model.parameters())
    n_head = sum(p.numel() for p in head.parameters())
    inactive = sum(p.numel() for p in model.gate.parameters()) if mode == "bilinear" else model.blocks.numel()
    decoder = sum(p.numel() for p in model.decoder.parameters())
    for h in (5, 8, 15):
        durations = []
        for k in range(20+runs):
            j = k % len(x)
            timing = propagate(model, head, "JacBlock-Diag", x[j:j+1, 0], u[j:j+1, :h], timed=True)
            if k >= 20:
                durations.append(timing)
        stats = {key: summary(values) for key, values in
                 zip(("rollout", "jacobians", "cov_prop", "total"), np.array(durations).T)}
        rows.append(dict(device=str(device), horizon=h, params_total=n_model+n_head,
                         params_deployed=n_model+n_head-inactive-decoder, n_runs=runs, **stats))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--system", choices=(*SYSTEMS, "both"), default="both")
    parser.add_argument("--mode", choices=(*MODES, "both"), default="both")
    parser.add_argument("--benchmark", action="store_true")
    parser.add_argument("--cuda", default="cuda:0")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    seeds = SEEDS[:1] if args.smoke else SEEDS
    for system, mode in product(SYSTEMS if args.system == "both" else (args.system,),
                                MODES if args.mode == "both" else (args.mode,)):
        seed = choose_seed(args.output, system, mode, seeds)
        model = batched_checkpoint(args.output, system, mode, seed)
        heads = {k: load_head(args.output, system, mode, k, seed, model) for k in MOMENT_HEADS}
        prefix = args.output / "evaluation" / f"{system}_{mode}"
        if args.benchmark:
            devices = [torch.device("cpu")]
            if args.cuda:
                devices.append(torch.device(args.cuda))
            results = [row for device in devices for row in
                       benchmark(args.output, system, mode, model, heads["JacBlock-Diag"], device,
                                 runs=5 if args.smoke else 300)]
            write_json(prefix.with_suffix(".latency.json"), dict(seed=seed, rows=results))
            print(system, mode, "latency complete", flush=True)
            continue
        diag = {"JacBlock-Diag": heads["JacBlock-Diag"]}
        causal = causal_audit(args.output, system, model, {k: heads[k] for k in MOMENT_HEADS[2:]})
        nominal = horizon_audit(args.output, system, model, heads)
        ood = [r for r in nominal if r["head"] == "JacBlock-Diag" and r["horizon"] in (1, 5)]
        for sigma in NOISES:
            if sigma != TRAIN_NOISE:
                ood.extend(horizon_audit(args.output, system, model, diag, sigma=sigma))
            if sigma >= TRAIN_NOISE:
                ood.extend(horizon_audit(args.output, system, model, diag, shift=True, sigma=sigma))
        write_json(prefix.with_suffix(".moments.json"), dict(system=system, mode=mode, seed=seed,
                                                            causal=causal, nominal=nominal, ood=ood))
        print(system, mode, "MC experiments complete", flush=True)


if __name__ == "__main__":
    main()
