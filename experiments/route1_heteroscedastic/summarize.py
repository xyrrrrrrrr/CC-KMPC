"""Audit complete paired grids and compute calibration and Pareto comparisons."""

from __future__ import annotations

import argparse
from functools import lru_cache
import json
from pathlib import Path

import numpy as np
import pandas as pd

from run_cc_kmpc import FRANKA_SEEDS
from run_closed_loop import PENDULUM_SEEDS
from stage1 import write_json

from experiments.route1_heteroscedastic.closed_loop import FRONTIER_CASES, KAPPA_GRID, METHODS
from experiments.route1_heteroscedastic.control import DETERMINISTIC
from experiments.route1_heteroscedastic.make_data import BACKGROUNDS


BOOTSTRAPS = 4000
CLOSE_KEYS = ["scenario", "system", "mode", "model_seed", "sigma"]
CAL_KEYS = ["system", "mode", "model_seed", "noise", "horizon", "group"]
CLOSE_PAIRS = (
    ("JacBlock-LRD", "Const-Cov"), ("JacBlock-LRD", "BlackBox-LRD"),
    ("JacBlock-LRD", "JacBlock-Diag"), ("JacBlock-LRD", DETERMINISTIC),
    ("JacBlock-LRD+Shift", "Const-Cov+Shift"), ("JacBlock-LRD", "Const-Cov+Shift"),
    ("JacBlock-LRD+Shift", "JacBlock-LRD"), ("Const-Cov+Shift", "Const-Cov"),
)
CAL_PAIRS = tuple(pair for pair in CLOSE_PAIRS if pair[1] != DETERMINISTIC)
CLOSE_METRICS = (
    "step_violation_pct", "boundary_violation_pct", "episode_violation", "positive_wall_violation_pct",
    "negative_wall_violation_pct", "max_violation", "mean_positive_depth", "rmse", "interior_rmse",
    "max_error", "raw_angle_rmse", "input_cost", "total_cost", "slack_activation_pct",
    "first_slack_activation_pct", "slack_max", "saturation_pct", "face_z_rms", "face_tail_pct", "face_brier",
)
CLOSE_PAIRED_METRICS = (
    "step_violation_pct", "boundary_violation_pct", "rmse", "interior_rmse",
    "input_cost", "total_cost", "slack_activation_pct",
)
CAL_PAIRED_METRICS = (
    "physical_nll", "centered_physical_nll", "lifted_nll", "directional_nll",
    "covariance_rel", "dir_std_relative_error", "gaussian_w2",
)


@lru_cache(maxsize=None)
def samples(count: int) -> np.ndarray:
    rng = np.random.default_rng(np.random.SeedSequence([2026120325, count]))
    return rng.integers(count, size=(BOOTSTRAPS, count), dtype=np.int32)


def stats(values: np.ndarray) -> dict:
    estimates = values[samples(len(values))].mean(1)
    return dict(
        n=len(values), mean=float(values.mean()), sd=float(values.std(ddof=1)),
        ci95_low=float(np.quantile(estimates, .025)), ci95_high=float(np.quantile(estimates, .975)),
        win=int(np.count_nonzero(values < -1e-12)), tie=int(np.count_nonzero(np.abs(values) <= 1e-12)),
        loss=int(np.count_nonzero(values > 1e-12)),
    )


def read_closed(root: Path) -> tuple[pd.DataFrame, dict]:
    cfg = json.loads((root / "closed_config.json").read_text())
    rows = []
    for shard in cfg["jobs"]:
        result = json.loads((root / "closed_shards" / f"{shard}.json").read_text())
        rows.extend(result["rows"])
    closures = pd.DataFrame(rows)
    assert len(closures) == cfg["episodes"] and int(closures["steps"].sum()) == cfg["steps"]
    assert not closures.duplicated(CLOSE_KEYS + ["method", "kappa", "episode_seed"]).any()
    assert np.array_equal(closures[["qp_solved", "qp_almost_solved", "qp_failures"]].sum(axis=1), closures.steps)
    hashed = closures.groupby(["scenario", "episode_seed"])["innovation_sha256"].nunique()
    assert (hashed == 1).all()
    for key, frame in closures.groupby(CLOSE_KEYS + ["method", "kappa"]):
        expected = PENDULUM_SEEDS if key[1] == "pendulum" else FRANKA_SEEDS
        assert np.array_equal(np.sort(frame.episode_seed), expected), key
    return closures, dict(episodes=len(rows), steps=cfg["steps"], paired_scenario_seed_groups=len(hashed),
                          unique_innovation_hashes=int(closures.innovation_sha256.nunique()),
                          shards=len(cfg["jobs"]), solved=int(closures.qp_solved.sum()),
                          almost_solved=int(closures.qp_almost_solved.sum()), fallbacks=int(closures.qp_failures.sum()))


def closed_summary(closures: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for key, frame in closures.groupby(CLOSE_KEYS + ["method", "kappa"], sort=True):
        totals = {name: int(frame[name].sum()) for name in
                  ("steps", "violations", "boundary_violations", "qp_solved", "qp_almost_solved", "qp_failures")}
        row = dict(zip(CLOSE_KEYS + ["method", "kappa"], key), episodes=len(frame),
                   escape_episodes=int(frame.left_upright.fillna(False).sum()),
                   worst_slack=frame.slack_max.max(), total_slack_episode_count=int((frame.slack_activation_pct > 0).sum()),
                   worst_violation=frame.max_violation.max(), **totals)
        for name in CLOSE_METRICS:
            row[name] = frame[name].mean()
            row[name + "_sd"] = frame[name].std(ddof=1)
        if (frame.boundary_steps > 0).any():
            assert np.isclose(row["boundary_violation_pct"], 100 * row["boundary_violations"] / frame.boundary_steps.sum())
        rows.append(row)
    return pd.DataFrame(rows)


def paired_closed(closures: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for key, frame in closures.groupby(CLOSE_KEYS, sort=True):
        groups = {(method, kappa): data.set_index("episode_seed").sort_index()
                  for (method, kappa), data in frame.groupby(["method", "kappa"])}
        for a, b in CLOSE_PAIRS:
            for kappa in KAPPA_GRID:
                left, right = groups.get((a, kappa)), groups.get((b, 0. if b == DETERMINISTIC else kappa))
                if left is None or right is None:
                    continue
                assert left.index.equals(right.index)
                for metric in CLOSE_PAIRED_METRICS:
                    delta = (left[metric] - right[metric]).dropna().to_numpy(dtype=float)
                    if len(delta):
                        rows.append(dict(zip(CLOSE_KEYS, key), method=a, baseline=b, kappa=kappa,
                                         metric=metric, **stats(delta)))
    return pd.DataFrame(rows)


def dominates(left: np.ndarray, right: np.ndarray, both: bool = False) -> np.ndarray:
    """Broadcast element-wise strict Pareto dominance over objective vectors."""
    if both:
        return np.all(left < right - 1e-12, axis=-1)
    return np.all(left <= right + 1e-12, axis=-1) & np.any(left < right - 1e-12, axis=-1)


def frontier(closures: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    points, pairs = [], []
    for key, frame in closures.groupby(CLOSE_KEYS, sort=True):
        if (key[0], key[2]) not in FRONTIER_CASES or not np.isclose(frame.kappa, KAPPA_GRID[-1]).any():
            continue
        condition = dict(zip(CLOSE_KEYS, key))
        groups = [(name, kappa, data.sort_values("episode_seed")) for (name, kappa), data in
                  frame.groupby(["method", "kappa"], sort=True)]
        seed_ids = groups[0][2].episode_seed.to_numpy()
        assert all(np.array_equal(seed_ids, data.episode_seed) for _, _, data in groups)
        samples_by_point = np.stack([d[["boundary_violation_pct", "rmse"]].to_numpy() for _, _, d in groups])
        observed = samples_by_point.mean(axis=1)
        overall_front = ~dominates(observed[:, None], observed[None, :]).any(axis=0)
        names = np.array([name for name, _, _ in groups])
        relevant = (
            ("JacBlock-LRD", "Const-Cov"), ("JacBlock-LRD", "Const-Cov+Shift"),
            ("JacBlock-LRD+Shift", "Const-Cov+Shift"), ("JacBlock-LRD+Shift", "JacBlock-LRD"),
        )
        # The same sampled episodes apply to all points, including different kappas.
        boot = samples_by_point[:, samples(len(seed_ids))].mean(2).transpose(1, 0, 2)
        for i, (name, kappa, data) in enumerate(groups):
            points.append(dict(**condition, method=name, kappa=kappa, boundary_violation_pct=observed[i, 0],
                               rmse=observed[i, 1], interior_rmse=data.interior_rmse.mean(),
                               input_cost=data.input_cost.mean(), total_cost=data.total_cost.mean(),
                               on_joint_front=bool(overall_front[i]), episodes=len(data)))
        for a, b in relevant:
            a_ids, b_ids = np.flatnonzero(names == a), np.flatnonzero(names == b)
            if not len(a_ids) or not len(b_ids):
                continue
            left, right = observed[a_ids], observed[b_ids]
            comparison = dominates(left[:, None], right[None, :])
            strict = dominates(left[:, None], right[None, :], both=True)
            reverse = dominates(right[:, None], left[None, :])
            boot_dom = dominates(boot[:, a_ids, None], boot[:, None, b_ids])
            covered = boot_dom.any(axis=1).all(axis=1)
            eligible_a, eligible_b = left[left[:, 0] <= 5.], right[right[:, 0] <= 5.]
            pairs.append(dict(
                **condition, method=a, baseline=b, baseline_points=len(b_ids),
                dominated=int(comparison.any(0).sum()), strictly_on_both=int(strict.any(0).sum()),
                reverse_dominated=int(reverse.any(0).sum()), sampled_grid_full_dominance=bool(comparison.any(0).all()),
                paired_bootstrap_dominance_fraction=float(covered.mean()),
                best_method_rmse_under_5pct=float(eligible_a[:, 1].min()) if len(eligible_a) else None,
                best_baseline_rmse_under_5pct=float(eligible_b[:, 1].min()) if len(eligible_b) else None,
            ))
    return pd.DataFrame(points), pd.DataFrame(pairs)


def calibration(tables: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    raw = pd.concat([pd.read_csv(tables / f"calibration_anchors_{system}.csv")
                     for system in ("pendulum", "franka")], ignore_index=True)
    truth = pd.read_csv(tables / "disturbance_truth.csv")
    expected_shape = {"pendulum": 500 + 2 * 128, "franka": 500 + 4 * 128}
    assert len(raw) == sum(expected_shape.values()) * 2 * 3 * (4 + 6) * 2
    assert len(truth) == sum(expected_shape.values()) * 2 * 2
    assert not raw.duplicated(CAL_KEYS + ["method", "anchor"]).any()
    metrics = [name for name in raw.columns if name not in [*CAL_KEYS, "method", "anchor", "anchor_origin"]]
    mean = raw.groupby(CAL_KEYS + ["method"], as_index=False)[metrics].mean()
    mean["anchors"] = raw.groupby(CAL_KEYS + ["method"]).size().to_numpy()
    records = []
    for keys in (CAL_KEYS, [key for key in CAL_KEYS if key != "model_seed"]):
        for key, frame in raw.groupby(keys, sort=True):
            index = "anchor"
            # For the pooled comparison, treat trained models as fixed repeats
            # and resample anchors jointly across all three model seeds.
            methods = {name: part.groupby(index)[list(CAL_PAIRED_METRICS)].mean()
                       for name, part in frame.groupby("method")}
            conditions = dict(zip(keys, key))
            for a, b in CAL_PAIRS:
                if a not in methods or b not in methods:
                    continue
                assert methods[a].index.equals(methods[b].index)
                deltas = methods[a] - methods[b]
                for metric in CAL_PAIRED_METRICS:
                    records.append(dict(
                        **conditions, method=a, baseline=b, metric=metric, **stats(deltas[metric].to_numpy())
                    ))
    return mean, pd.DataFrame(records)


def latency(root: Path) -> pd.DataFrame:
    file = root / "microbenchmark.json"
    results = []
    for row in json.loads(file.read_text()):
        times = np.asarray(row.pop("timing_ms"))
        assert times.shape == (300, 4) and np.isfinite(times).all()
        total = times[:, 3]
        split = dict(zip(("rollout_ms", "assembly_ms", "solve_ms", "mean_ms"), times.mean(0)))
        results.append(dict(
            **row, **split, median_ms=np.median(total), p95_ms=np.quantile(total, .95),
            p99_ms=np.quantile(total, .99), max_ms=total.max(), over_5ms=int((total >= 5.).sum()),
        ))
    assert len(results) == 4 * len(METHODS)
    return pd.DataFrame(results)


def write_table(tables: Path, name: str, frame: pd.DataFrame) -> None:
    target = tables / f"{name}.csv"
    temporary = target.with_suffix(".tmp")
    frame.to_csv(temporary, index=False)
    temporary.replace(target)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = args.output
    tables = root / "tables"
    closures, verified = read_closed(root)
    design = json.loads((root / "manifold_dare.json").read_text())
    selected = {(r["system"], r["mode"]): r["seed"] for r in design if r["selected"]}
    closures["selected"] = [seed == selected[system, mode] for system, mode, seed in
                            zip(closures.system, closures["mode"], closures.model_seed)]
    grouped = closed_summary(closures)
    calibration_summary, cal_differences = calibration(tables)
    points, dominance = frontier(closures)
    lat = latency(root)
    data = dict(
        closed_episodes=closures, closed_summary=grouped, closed_paired=paired_closed(closures),
        pareto_points=points, front_dominance=dominance, calibration_summary=calibration_summary,
        calibration_paired=cal_differences, latency=lat,
    )
    for name, frame in data.items():
        write_table(tables, name, frame)
    verified.update(
        table_rows={name: len(frame) for name, frame in data.items()},
        real_time_5ms_all_selected_jac=bool((lat[lat.method.str.startswith("JacBlock-LRD")].over_5ms == 0).all()),
        max_seed_slack_pct=float(closures.slack_activation_pct.max()),
        worst_slack=float(closures.slack_max.max()),
        max_seed_saturation_pct=float(closures.saturation_pct.max()),
        pendulum_escape_episodes=int(closures.left_upright.fillna(False).sum()),
        all_zero_stage1_drift=all(
            json.loads(Path(head["path"]).with_name("metrics.json").read_text())["stage1_max_change"] == 0.
            for item in design for head in item["heads"].values()
        ),
    )
    assert verified["all_zero_stage1_drift"]
    write_json(root / "verification.json", verified)
    print(verified, flush=True)


if __name__ == "__main__":
    main()
