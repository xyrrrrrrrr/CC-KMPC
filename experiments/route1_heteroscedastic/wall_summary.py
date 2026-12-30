"""Aggregate all paired seed results and compare operating points at a safety limit."""

import argparse
from functools import lru_cache
from itertools import product
import json
from pathlib import Path

import numpy as np
import pandas as pd
from stage1 import write_json

from experiments.route1_heteroscedastic import rank3
from experiments.route1_heteroscedastic.closed_loop import FRANKA_SEEDS, KAPPA, PENDULUM_SEEDS
from experiments.route1_heteroscedastic.summarize import dominates, stats, write_table
from experiments.route1_heteroscedastic.wall_validation import SWEEPS


RISK_LIMIT = 5.
MATCH_BAND = 1.
KEYS = ["system", "scenario", "mode", "sigma"]
ERRORS = ["quiet_rmse", "rmse"]
METRICS = ["noisy_risk_pct", "quiet_risk_pct", "max_violation", "quiet_rmse", "interior_rmse", "rmse",
           "input_cost", "total_cost", "slack_activation_pct", "slack_max"]


def aggregate_training(tables):
    runs = pd.read_csv(tables / "stage2_by_seed.csv")
    assert len(runs) == 54 and not runs.duplicated(["system", "mode", "method", "seed"]).any()
    measures = ["nll", "phys_nll", "nmse_phys", "nmse_full"]
    rows = []
    for (system, mode, method), entries in runs.groupby(["system", "mode", "method"], sort=False):
        assert tuple(sorted(entries.seed)) == (2, 17, 53)
        assert entries.parameters.nunique() == 1
        row = dict(system=system, mode=mode, method=method, parameters=int(entries.parameters.iloc[0]))
        for metric in measures:
            row[metric + "_mean"] = entries[metric].mean()
            row[metric + "_sd"] = entries[metric].std(ddof=1)
        rows.append(row)
    write_table(tables, "stage2_summary", pd.DataFrame(rows))
    contexts = pd.read_csv(tables / "wall_calibration_by_context.csv")
    assert not contexts.duplicated(KEYS + ["method", "side", "seed", "context"]).any()
    columns = ["nmse", "cov90", "centered_nmse", "centered_cov90", "nll",
               "std_error_pct", "predicted_std", "true_std", "diagonalized_true_std"]
    split = contexts.groupby(KEYS + ["side", "method", "seed"], as_index=False, sort=False)[columns].mean()
    summary = split.groupby(KEYS + ["side", "method"], as_index=False, sort=False)[columns].agg(["mean", "std"])
    summary.columns = ["_".join(x for x in column if x) if isinstance(column, tuple) else column
                       for column in summary.columns]
    write_table(tables, "wall_scores_by_seed", split)
    write_table(tables, "wall_scores_summary", summary)


@lru_cache(maxsize=None)
def signs(n):
    if n <= 15:
        ints = np.arange(1 << n)[:, None]
        return (2.*((ints >> np.arange(n)) & 1) - 1.), True
    rng = np.random.default_rng(2026120331)
    return (2.*rng.integers(0, 2, size=(16384, n), dtype=np.int8) - 1.), False


def add_p_values(rows, differences):
    if not rows:
        return
    weights, exact = signs(len(differences[0]))
    matrix = np.stack(differences, axis=1)
    observed = np.abs(matrix.sum(0))
    flips = np.abs(weights @ matrix)
    exceed = np.sum(flips >= observed - 1e-12, axis=0)
    raw = exceed / len(weights) if exact else (exceed + 1) / (len(weights) + 1)
    # Holm across every tested kappa pair and both RMSE outcomes in this condition.
    order = np.argsort(raw)
    adjusted = np.empty(len(raw))
    adjusted[order] = np.minimum(1., np.maximum.accumulate(raw[order] * np.arange(len(raw), 0, -1)))
    for row, p, adj in zip(rows, raw, adjusted):
        row.update(p_value=p, holm=adj)


def operating_points(frame):
    rows, comparisons, best = [], [], []
    for key, group in frame.groupby(KEYS, sort=True):
        condition = dict(zip(KEYS, key))
        system, scenario, _, sigma = key
        if scenario not in SWEEPS:
            continue
        lrd = rank3.RANK3 if system == "franka" else "JacBlock-LRD"
        methods = ("Const-Cov", "JacBlock-Diag", lrd)
        if sigma == .005:
            methods += ("Const-Cov+Shift", lrd + "+Shift")
        eligible = group[group.method.isin(methods)]
        series = {point: d.sort_values("episode_seed") for point, d in eligible.groupby(["method", "kappa"])}
        means = {point: data[["noisy_risk_pct", *ERRORS]].mean() for point, data in series.items()}
        obj = np.stack([values[["noisy_risk_pct", "rmse"]].to_numpy() for values in means.values()])
        front = ~dominates(obj[:, None], obj[None, :]).any(axis=0)
        for (point, val), is_front in zip(means.items(), front):
            rows.append(dict(**condition, method=point[0], kappa=point[1], **val.to_dict(), front=bool(is_front)))
        for method, metric in product(methods, ERRORS):
            feasible = [point for point, mean in means.items() if point[0] == method and mean["noisy_risk_pct"] <= RISK_LIMIT]
            if feasible:
                point = min(feasible, key=lambda pid: (means[pid][metric], means[pid]["noisy_risk_pct"]))
                best.append(dict(**condition, method=method, best_for=metric, kappa=point[1], **means[point].to_dict()))
        contrasts = [(lrd, "Const-Cov"), (lrd, "JacBlock-Diag"), ("JacBlock-Diag", "Const-Cov")]
        if sigma == .005:
            contrasts += [(lrd+"+Shift", lrd), (lrd+"+Shift", "Const-Cov+Shift")]
        local_results, diffs = [], []
        for lhs, rhs in contrasts:
            left = [point for point in means if point[0] == lhs]
            right = [point for point in means if point[0] == rhs]
            for a, b in product(left, right):
                risk_a, risk_b = means[a]["noisy_risk_pct"], means[b]["noisy_risk_pct"]
                both_safe = max(risk_a, risk_b) <= RISK_LIMIT
                a_run, b_run = series[a], series[b]
                np.testing.assert_array_equal(a_run.episode_seed, b_run.episode_seed)
                for metric in ERRORS:
                    delta = a_run[metric].to_numpy() - b_run[metric].to_numpy()
                    local_results.append(dict(
                        **condition, method=lhs, baseline=rhs, kappa=a[1], baseline_kappa=b[1], metric=metric,
                        risk=risk_a, baseline_risk=risk_b, both_safe=both_safe,
                        equal_risk_band=both_safe and abs(risk_a-risk_b) <= MATCH_BAND, **stats(delta),
                    ))
                    diffs.append(delta)
        add_p_values(local_results, diffs)
        comparisons.extend(local_results)
    return pd.DataFrame(rows), pd.DataFrame(comparisons), pd.DataFrame(best)


def read_episodes(output):
    cfg = json.loads((output / "jobs.json").read_text())
    rows = []
    for stem in cfg["shards"]:
        rows.extend(json.loads((output / "shards" / (stem + ".json")).read_text()))
    frame = pd.DataFrame(rows)
    assert len(frame) == cfg["episodes"] and frame.steps.sum() == cfg["steps"]
    assert not frame.duplicated(KEYS + ["method", "kappa", "episode_seed"]).any()
    assert (frame.groupby(["scenario", "episode_seed"]).innovation_sha256.nunique() == 1).all()
    assert np.array_equal(frame[["qp_solved", "qp_almost_solved", "qp_failures"]].sum(axis=1), frame.steps)
    for key, runs in frame.groupby(KEYS + ["method", "kappa"], sort=False):
        seeds = PENDULUM_SEEDS if key[0] == "pendulum" else FRANKA_SEEDS
        np.testing.assert_array_equal(np.sort(runs.episode_seed), seeds)
    return frame


def summarize(output):
    tables = output / "tables"
    aggregate_training(tables)
    frame = read_episodes(output)
    write_table(tables, "wall_episodes", frame)
    grouping = KEYS + ["method", "kappa"]
    rows = []
    for key, data in frame.groupby(grouping, sort=False):
        row = dict(zip(grouping, key), episodes=len(data), worst_depth=data.max_violation.max(),
                   peak_slack=data.slack_max.max(), qp_failures=int(data.qp_failures.sum()),
                   quiet_steps=int(data.quiet_steps.iloc[0]), noisy_steps=int(data.noisy_steps.iloc[0]))
        for col in METRICS:
            row[col] = data[col].mean()
            row[col+"_sd"] = data[col].std(ddof=1)
        rows.append(row)
    summary = pd.DataFrame(rows)
    write_table(tables, "wall_closed_summary", summary)
    write_table(tables, "wall_closed_primary", summary[summary.kappa.isin([0, KAPPA])])
    for name, table in zip(("wall_pareto", "wall_matched_pairs", "wall_best_below_5"), operating_points(frame)):
        write_table(tables, name, table)
    timers = json.loads((output / "timing.json").read_text())
    write_table(tables, "timing", pd.DataFrame([{k: v for k, v in r.items() if k != "times"} for r in timers]))
    gate = pd.read_json(output / "zero_gate.json")
    write_table(tables, "zero_gate", gate)
    anomaly_columns = KEYS + ["method", "kappa", "episode_seed", "max_violation", "qp_failures", "failures",
                              "left_upright", "slack_activation_pct", "slack_max",
                              "saturation_pct", "max_ms"]
    anomalies = frame[(frame.qp_failures > 0) | (frame.qp_almost_solved > 0) | frame.left_upright.eq(True) |
                      (frame.slack_activation_pct > 0) | (frame.saturation_pct > 0) | (frame.max_ms >= 2.)]
    write_table(tables, "closed_anomalies", anomalies[anomaly_columns])
    report = dict(episodes=len(frame), steps=int(frame.steps.sum()), qp_solved=int(frame.qp_solved.sum()),
                  qp_almost_solved=int(frame.qp_almost_solved.sum()), qp_failed=int(frame.qp_failures.sum()),
                  episodes_left_upright=int(frame.left_upright.eq(True).sum()),
                  episodes_slack=int(frame.slack_activation_pct.gt(0).sum()),
                  peak_activation_pct=float(frame.slack_activation_pct.max()),
                  peak_slack=float(frame.slack_max.max()), peak_saturation_pct=float(frame.saturation_pct.max()),
                  selected_gate_pass=int(gate[gate.selected].passed.sum()), selected_gate_count=int(gate.selected.sum()),
                  all_gate_pass=int(gate.passed.sum()), all_gate_count=len(gate),
                  serial_exceeds_2ms=sum(row["at_least_2ms"] for row in timers),
                  serial_max_ms=max(row["max_ms"] for row in timers),
                  parallel_episodes_with_step_ge_2ms=int(frame.max_ms.ge(2.).sum()),
                  parallel_max_ms=float(frame.max_ms.max()))
    write_json(output / "verification.json", report)
    print(report, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    summarize(args.output)


if __name__ == "__main__":
    main()
