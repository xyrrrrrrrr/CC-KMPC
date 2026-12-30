"""Score conditional distributions on paired simulator Monte Carlo transitions."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import math
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.stats import chi2
import torch

from metrics import sample_covariance, wasserstein
from stage1 import MODES

from experiments.rep_verification.data import SYSTEMS, archive, coordinate_maps, save
from experiments.route1_heteroscedastic import pendulum
from experiments.route1_heteroscedastic.control import (
    SHIFTS, archived_heads, archived_model, covariance, extra_variance, make_scenarios, model_record,
)
from experiments.route1_heteroscedastic.make_data import BACKGROUNDS, DRAW_DIM, panda_rollouts, pendulum_rollouts
from experiments.route1_heteroscedastic.train import HEADS


MC_SEED = 2026120324
MC_HORIZON = 5
MC_REPEATS = 200
TEST_ANCHORS = 500
WALL_ANCHORS = 128
ONE_SIDED_95 = 1.6448536269514722
TWO_SIDED_95 = 1.959963984540054


def select_anchors(root: Path, system: str, scenarios: dict, smoke: bool) -> dict:
    """Draw one anchor per held-out trajectory, plus independent wall contexts."""
    rng = np.random.default_rng(MC_SEED)
    center, scale, limit = coordinate_maps(system)
    with np.load(archive(root, system, "test", BACKGROUNDS[0])) as test:
        x, u = test["x"], test["u"]
    trajectories, steps, actions = [], [], []
    for j in rng.permutation(len(x)):
        candidates = rng.permutation(x.shape[1] - MC_HORIZON)
        for i in candidates:
            # Avoid extreme normalized states outside the intended operating box.
            if np.max(np.abs(x[j, i])) <= 1.:
                trajectories.append(j)
                steps.append(i)
                actions.append(u[j, i:i+MC_HORIZON])
                break
        if len(trajectories) == (12 if smoke else TEST_ANCHORS):
            break
    assert len(trajectories) == (12 if smoke else TEST_ANCHORS)
    initial = x[trajectories, steps]
    n = initial.shape[1]
    normal = np.eye(n)[np.zeros(len(initial), dtype=int)] if system == "pendulum" else np.eye(n)[np.arange(len(initial)) % n]
    blocks = [(initial, np.stack(actions), normal, "heldout", np.asarray(trajectories))]
    count = 8 if smoke else WALL_ANCHORS
    if system == "pendulum":
        for name, direction in (("quiet-wall", -1.), ("noisy-wall", 1.)):
            theta = direction * rng.uniform(.285, .300, count)
            omega = rng.normal(0., .12, count)
            commands = -5. * np.sin(theta[:, None]) + .12 * rng.standard_normal((count, MC_HORIZON))
            commands = np.clip(commands / limit[0], -1., 1.)[..., None]
            normals = np.broadcast_to([direction, 0.], (count, n))
            blocks.append((np.column_stack((theta, omega)) / scale, commands, normals, name, np.arange(count)))
    else:
        for name, scenario in scenarios.items():
            if scenario.system != system:
                continue
            edges = np.flatnonzero(scenario.boundary[:scenario.steps-MC_HORIZON+1])
            interior = np.flatnonzero(scenario.interior[:scenario.steps-MC_HORIZON+1])
            edge_count = min(3 * count // 4, len(edges))
            selected = np.r_[rng.choice(edges, edge_count, replace=False),
                             rng.choice(interior, count-edge_count, replace=False)]
            positions = scenario.refs[:, :len(limit)] * scale[:len(limit)] + center[:len(limit)]
            policy = np.clip(np.diff(positions, axis=0) / (.02 * limit), -1., 1.)
            commands = policy[selected[:, None] + np.arange(MC_HORIZON)[None]]
            phys = scenario.refs[selected+1] * scale + center
            depths = (phys @ scenario.physical_Gamma.T - scenario.physical_gamma) / np.linalg.norm(scenario.physical_Gamma, axis=1)
            normals = scenario.Gamma[depths.argmax(1)]
            blocks.append((scenario.refs[selected], commands, normals, name, selected))
    return dict(
        x=np.concatenate([row[0] for row in blocks]).astype(np.float64),
        u=np.concatenate([row[1] for row in blocks]).astype(np.float64),
        normals=np.concatenate([row[2] for row in blocks]),
        group=np.concatenate([np.repeat(row[3], len(row[0])) for row in blocks]),
        origin=np.concatenate([row[4] for row in blocks]),
    )


def mc_block(job) -> tuple[np.ndarray, np.ndarray]:
    system, seed, xs, us, repeats = job
    rng = np.random.default_rng(seed)
    draws = rng.standard_normal((len(xs) * repeats, MC_HORIZON, DRAW_DIM[system]))
    x, u = np.repeat(xs, repeats, axis=0), np.repeat(us, repeats, axis=0)
    simulate = pendulum_rollouts if system == "pendulum" else panda_rollouts
    results = []
    for sigma in BACKGROUNDS:
        states = simulate(x, u, draws, sigma)
        results.append(states[:, (1, MC_HORIZON)].reshape(len(xs), repeats, 2, xs.shape[-1]))
    return tuple(results)


def simulate_mc(system: str, anchors: dict, repeats: int, workers: int) -> tuple[np.ndarray, np.ndarray]:
    # Fixed blocks and seed sequence keep these samples independent of worker count.
    ids = np.array_split(np.arange(len(anchors["x"])), math.ceil(len(anchors["x"]) / 16))
    seeds = np.random.SeedSequence([MC_SEED, 2 if system == "pendulum" else 14]).spawn(len(ids))
    jobs = [(system, seed, anchors["x"][block], anchors["u"][block], repeats) for seed, block in zip(seeds, ids)]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        samples = list(pool.map(mc_block, jobs))
    return tuple(np.concatenate(blocks) for blocks in zip(*samples))


def rollout(model, head, x: torch.Tensor, u: torch.Tensor, shift: float) -> tuple[list, list]:
    """Fixed-input mean and moment propagation at horizons one and five."""
    z = model.lift(x)
    cov = torch.zeros((len(x), model.h, model.h), dtype=x.dtype)
    means, covariances = [], []
    for k, command in enumerate(u.unbind(dim=1), 1):
        z_next = model(z, command)
        jac = model.predictor_state_jacobian(z, command)
        cov = jac @ cov @ jac.transpose(-1, -2) + covariance(model, head, z, command, z_next, shift)
        cov = .5 * (cov + cov.transpose(-1, -2))
        z = z_next
        if k in (1, MC_HORIZON):
            means.append(z)
            covariances.append(cov)
    return means, covariances


def scores(model, actual: torch.Tensor, mean: torch.Tensor, full: torch.Tensor, direction: torch.Tensor) -> dict:
    """Per-anchor proper scores, empirical coverage, and covariance-only diagnostics."""
    n = model.n
    physical = full[..., :n, :n]
    empirical_mean = actual.mean(dim=1)
    empirical = sample_covariance(actual)
    residual = actual - mean[:, None, :n]
    centered = actual - empirical_mean[:, None]
    chol = torch.linalg.cholesky(physical)
    nll, mahal = gaussian_scores(residual, chol)
    centered_nll, centered_mahal = gaussian_scores(centered, chol)
    full_nll, _ = gaussian_scores(model.lift(actual) - mean[:, None], torch.linalg.cholesky(full))
    sigma_marginal = physical.diagonal(dim1=-2, dim2=-1).sqrt()
    var_dir = torch.einsum("bi,bij,bj->b", direction, physical, direction)
    true_var_dir = torch.einsum("bi,bij,bj->b", direction, empirical, direction)
    sigma_dir = var_dir.sqrt()
    projected = (residual * direction[:, None]).sum(-1)
    standardized = projected / sigma_dir[:, None]
    proj_nll = .5 * (standardized.square().mean(1) + var_dir.log() + math.log(2 * math.pi))
    covariance_error = (physical - empirical).norm(dim=(-2, -1)) / empirical.norm(dim=(-2, -1))
    offdiag_residual = (physical - empirical)
    offdiag_residual = offdiag_residual - torch.diag_embed(offdiag_residual.diagonal(dim1=-2, dim2=-1))
    ellipse = chi2.ppf(.95, df=n)
    return dict(
        physical_nll=nll.mean(1), centered_physical_nll=centered_nll.mean(1), lifted_nll=full_nll.mean(1),
        directional_nll=proj_nll,
        gaussian_w2=wasserstein(mean[..., :n], physical, empirical_mean, empirical),
        mean_mse=(mean[..., :n] - empirical_mean).square().mean(1),
        covariance_rel=covariance_error,
        offdiag_error_over_true_norm=offdiag_residual.norm(dim=(-2, -1)) / empirical.norm(dim=(-2, -1)),
        ell95=(mahal <= ellipse).double().mean(1),
        ell95_centered=(centered_mahal <= ellipse).double().mean(1),
        marg95=(residual.abs() <= TWO_SIDED_95 * sigma_marginal[:, None]).double().mean((1, 2)),
        dir_tail=(standardized > ONE_SIDED_95).double().mean(1),
        dir_tail_centered=((centered * direction[:, None]).sum(-1) >
                           ONE_SIDED_95 * sigma_dir[:, None]).double().mean(1),
        dir_std_relative_error=(sigma_dir / true_var_dir.sqrt() - 1).abs(),
        dir_std=sigma_dir, true_dir_std=true_var_dir.sqrt(),
        trace=physical.diagonal(dim1=-2, dim2=-1).sum(-1),
        true_trace=empirical.diagonal(dim1=-2, dim2=-1).sum(-1),
    )


def gaussian_scores(residuals: torch.Tensor, chol: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Factor each covariance once and score all repeated draws at its anchor."""
    white = torch.linalg.solve_triangular(chol, residuals.transpose(1, 2), upper=False)
    squared = white.square().sum(1)
    constant = 2 * chol.diagonal(dim1=-2, dim2=-1).log().sum(-1) + chol.shape[-1] * math.log(2 * math.pi)
    return .5 * (squared + constant[:, None]), squared


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(dict.fromkeys(key for row in rows for key in row)))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


@torch.no_grad()
def evaluate(root: Path, system: str, anchors: dict, samples: tuple) -> list[dict]:
    rows = []
    for mode in MODES:
        for record in model_record(root, system, mode)["rows"]:
            model = archived_model(record, system, mode)
            heads = archived_heads(root, record, system, mode, model)
            for sigma, observed in zip(BACKGROUNDS, samples):
                methods = (*HEADS, *SHIFTS) if sigma == BACKGROUNDS[-1] else HEADS
                for method in methods:
                    head = heads[method.split("+", 1)[0]]
                    shift = extra_variance(method, sigma)
                    for start in range(0, len(observed), 32):
                        stop = min(start + 32, len(observed))
                        x, u, normal = (torch.from_numpy(anchors[key][start:stop]) for key in ("x", "u", "normals"))
                        means, covs = rollout(model, head, x, u, shift)
                        for i, horizon in enumerate((1, MC_HORIZON)):
                            actual = torch.from_numpy(observed[start:stop, :, i].copy())
                            values = scores(model, actual, means[i], covs[i], normal)
                            matrix = torch.stack(list(values.values()), dim=1).numpy()
                            if not np.isfinite(matrix).all():
                                raise FloatingPointError(f"{system}/{mode}/{record['seed']}/{method}/{sigma}/{horizon}")
                            for j, row in enumerate(matrix, start):
                                rows.append(dict(system=system, mode=mode, model_seed=record["seed"], method=method,
                                                 noise=sigma, horizon=horizon, group=anchors["group"][j],
                                                 anchor=j, anchor_origin=anchors["origin"][j],
                                                 **dict(zip(values, row))))
            print(system, mode, record["seed"], "Monte Carlo scores complete", flush=True)
    return rows


def truth(system: str, anchors: dict, samples: tuple) -> list[dict]:
    rows = []
    for sigma, data in zip(BACKGROUNDS, samples):
        for i, horizon in enumerate((1, MC_HORIZON)):
            current = torch.from_numpy(data[:, :, i].copy())
            empirical = sample_covariance(current).numpy()
            diagonal = np.diagonal(empirical, axis1=-2, axis2=-1)
            offdiag = empirical - diagonal[..., None] * np.eye(empirical.shape[-1])
            projected = np.sqrt(np.einsum("bi,bij,bj->b", anchors["normals"], empirical, anchors["normals"]))
            if system == "pendulum" and horizon == 1:
                analytic = pendulum.conditional_covariance(anchors["x"], anchors["u"][:, 0], sigma)
                difference = np.linalg.norm(empirical-analytic, axis=(1, 2)) / np.linalg.norm(analytic, axis=(1, 2))
            else:
                difference = [None] * len(current)
            for a, group in enumerate(anchors["group"]):
                rows.append(dict(
                    system=system, anchor=a, group=group, noise=sigma, horizon=horizon,
                    covariance_trace=float(np.trace(empirical[a])), projected_std=projected[a],
                    offdiag_fro_fraction=float(np.linalg.norm(offdiag[a]) / np.linalg.norm(empirical[a])),
                    analytic_cov_relative_error=difference[a],
                ))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--references", type=Path, required=True)
    parser.add_argument("--prior-walls", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    out = args.output / "preflight" if args.smoke else args.output
    tables = out / "tables"
    scenarios = make_scenarios(args.references, args.prior_walls)
    truth_rows = []
    for system in SYSTEMS:
        started = perf_counter()
        anchors = select_anchors(args.output, system, scenarios, args.smoke)
        repeats = 48 if args.smoke else MC_REPEATS
        path = out / "data" / f"{system}_mc_route1.npz"
        _, group_code = np.unique(anchors["group"], return_inverse=True)
        numeric = {name: arr for name, arr in anchors.items() if name != "group"}
        numeric["group_id"] = group_code
        if path.is_file():
            with np.load(path) as stored:
                for name, arr in numeric.items():
                    np.testing.assert_array_equal(stored[name], arr)
                samples = stored["nominal"], stored["ood"]
                assert samples[0].shape[1] == repeats
        else:
            samples = simulate_mc(system, anchors, repeats, args.workers)
            save(path, **numeric, nominal=samples[0], ood=samples[1])
        print(f"{system} simulation {len(anchors['x'])} x {repeats} in {perf_counter()-started:.2f}s", flush=True)
        rows = evaluate(args.output, system, anchors, samples)
        write_csv(tables / f"calibration_anchors_{system}.csv", rows)
        truth_rows.extend(truth(system, anchors, samples))
    write_csv(tables / "disturbance_truth.csv", truth_rows)


if __name__ == "__main__":
    main()
