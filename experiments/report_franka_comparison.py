"""Combine legacy DKUC/RKVAE and tuned robust Franka results.

The legacy runs use ten trials while the robust matrix uses one hundred.  The
report keeps that sample count in every row and never silently pools trials.
Only sigma values present for a method/task are reported; the trajectory plots
use trial 000 as a representative, paired reference-path visualization.
"""
import argparse
import csv
import json
import re
from pathlib import Path

import numpy as np


BASELINE_METHODS = {
    "dkuc": "DKUC",
    "rkvae_bilinear": "RKVAE-BILINEAR",
    "rkvae_lifted": "RKVAE-LIFTED",
}
ROBUST_METHODS = {
    "tube_mpc": "Tube Koopman MPC",
    "eso": "ESO Koopman",
    "hinf": "H-infinity",
    "ftsmc": "FTSMC",
}
COLORS = {
    "DKUC": "#6b7280",
    "RKVAE-BILINEAR": "#2563eb",
    "RKVAE-LIFTED": "#dc2626",
    "Tube Koopman MPC": "#0891b2",
    "ESO Koopman": "#7c3aed",
    "H-infinity": "#ca8a04",
    "FTSMC": "#ea580c",
}


def sigma_tag(sigma):
    return f"{sigma:g}".replace(".", "")


def metric_row(path, method, system="franka"):
    data = json.loads((path / "metrics.json").read_text())
    cfg = data.get("config", {})
    trials = data.get("trials", [])
    completed = [row for row in trials if row.get("completed")]
    values = {}
    for key in ("position_rmse_m", "position_tail_rmse_m", "position_max_error_m",
                "median_latency_ms", "p95_latency_ms"):
        x = [row[key] for row in completed if row.get(key) is not None]
        values[key] = float(np.mean(x)) if x else None
    sigma = float(cfg.get("sigma", np.nan))
    task = cfg.get("task")
    return {
        "system": system,
        "task": task,
        "sigma": sigma,
        "method": method,
        "trials": len(trials),
        "completed_trials": len(completed),
        "completion_rate": data.get("completion_rate"),
        "cost_mean": data.get("completed_cost_mean"),
        **values,
        "source": str(path),
    }


def parse_baselines(root):
    rows = []
    for path in root.glob("*/metrics.json"):
        name = path.parent.name
        # DKUC directories include gain10; RKVAE bilinear has a rerun variant.
        if name.startswith("dkuc_gain10_"):
            match = re.match(r"dkuc_gain10_(eight|star)_sigma([0-9]+)", name)
            method = "DKUC"
        elif name.startswith("rkvae_bilinear_"):
            match = re.match(r"rkvae_bilinear(?:_rerun)?_(?:(eight|star)_)?sigma([0-9]+)", name)
            method = "RKVAE-BILINEAR"
        elif name.startswith("rkvae_lifted_"):
            match = re.match(r"rkvae_lifted_(?:(eight|star)_)?sigma([0-9]+)", name)
            method = "RKVAE-LIFTED"
        else:
            continue
        if not match:
            continue
        data = json.loads(path.read_text())
        cfg = data.get("config", {})
        task, tag = match.groups()
        task = task or cfg.get("task", "eight")
        # Directory names are authoritative for these older metrics files.
        sigma = float(cfg.get("sigma", 0.0 if tag == "0" else float("0." + tag)))
        row = metric_row(path.parent, method)
        row["task"] = task
        row["sigma"] = sigma
        rows.append(row)
    return rows


def parse_robust(root):
    rows = []
    for path in root.glob("*/metrics.json"):
        name = path.parent.name
        method_key = next((key for key in ROBUST_METHODS if name.startswith(key + "_")), None)
        if method_key is None:
            continue
        row = metric_row(path.parent, ROBUST_METHODS[method_key])
        rows.append(row)
    return rows


def write_report(rows, output):
    output.mkdir(parents=True, exist_ok=True)
    # Older directories contain both an initial short run and a rerun for the
    # bilinear branch. Prefer the rerun so one method/task/sigma has one row.
    unique = {}
    for row in rows:
        key = (row["task"], row["sigma"], row["method"])
        previous = unique.get(key)
        if previous is None or ("rerun" in row["source"] and "rerun" not in previous["source"]):
            unique[key] = row
    rows = list(unique.values())
    rows = sorted(rows, key=lambda row: (row["task"], row["sigma"], row["method"]))
    fields = ["system", "task", "sigma", "method", "trials", "completed_trials",
              "completion_rate", "cost_mean", "position_rmse_m", "position_tail_rmse_m",
              "position_max_error_m", "median_latency_ms", "p95_latency_ms", "source"]
    with (output / "combined_summary.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    (output / "combined_summary.json").write_text(json.dumps(rows, indent=2, allow_nan=False))
    methods = list(BASELINE_METHODS.values()) + list(ROBUST_METHODS.values())
    lines = [
        "# Franka Controller Comparison",
        "",
        "This report combines the legacy DKUC/RKVAE runs with the tuned robust-controller matrix.",
        "Trial counts are retained per row; legacy baselines and robust methods were not pooled.",
        "",
        "| Task | Sigma | Method | Trials | Completion | Cost | EE RMSE (m) | Tail RMSE (m) |",
        "|---|---:|---|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        def fmt(value):
            return "-" if value is None else f"{value:.5g}" if isinstance(value, float) else str(value)
        lines.append("| {task} | {sigma:g} | {method} | {trials} | {completion} | {cost} | {rmse} | {tail} |".format(
            task=row["task"], sigma=row["sigma"], method=row["method"], trials=row["trials"],
            completion=fmt(row["completion_rate"]), cost=fmt(row["cost_mean"]),
            rmse=fmt(row["position_rmse_m"]), tail=fmt(row["position_tail_rmse_m"])))
    lines += [
        "", "## Figures", "",
        "Each all-method figure contains the desired Y-Z path, representative trial 000 trajectories, "
        "and end-effector position-error curves. Figures are generated only when all seven methods "
        "have the requested task/sigma pair.", "",
    ]
    for image in sorted(output.glob("franka_*_all_methods.png")):
        lines.append(f"- [{image.name}]({image.name})")
    (output / "combined_report.md").write_text("\n".join(lines) + "\n")
    return rows


def baseline_path(root, method, task, sigma):
    tag = sigma_tag(sigma)
    if method == "DKUC":
        name = f"dkuc_gain10_{task}_sigma{tag}"
    elif method == "RKVAE-BILINEAR":
        names = ([f"rkvae_bilinear_rerun_sigma{tag}", f"rkvae_bilinear_sigma{tag}"]
                 if task == "eight" else
                 [f"rkvae_bilinear_{task}_sigma{tag}"])
        name = next((x for x in names if (root / x).is_dir()), names[0])
    else:
        names = ([f"rkvae_lifted_sigma{tag}"] if task == "eight"
                 else [f"rkvae_lifted_{task}_sigma{tag}"])
        name = next((x for x in names if (root / x).is_dir()), names[0])
    return root / name


def robust_path(root, method, task, sigma):
    key = {value: name for name, value in ROBUST_METHODS.items()}[method]
    return root / f"{key}_{task}_sigma{sigma_tag(sigma)}"


def plot_task(task, sigmas, baseline_root, robust_root, output, require_all=True):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    methods = list(BASELINE_METHODS.values()) + list(ROBUST_METHODS.values())
    for sigma in sigmas:
        records = []
        for method in methods:
            path = (baseline_path(baseline_root, method, task, sigma)
                    if method in BASELINE_METHODS.values()
                    else robust_path(robust_root, method, task, sigma))
            trial = path / "trial_000.npz"
            if not trial.exists():
                continue
            with np.load(trial) as data:
                if "ee" not in data or "targets" not in data:
                    continue
                ee = np.asarray(data["ee"])
                targets = np.asarray(data["targets"])
            length = min(len(ee), len(targets))
            records.append((method, ee[:length], targets[:length]))
        if not records or (require_all and len(records) != len(methods)):
            continue
        desired = records[0][2]
        fig, axes = plt.subplots(1, 2, figsize=(15, 5), constrained_layout=True)
        ax = axes[0]
        ax.plot(desired[:, 1], desired[:, 2], "k--", linewidth=1.8, label="Desired")
        for method, ee, _ in records:
            ax.plot(ee[:, 1], ee[:, 2], color=COLORS[method], linewidth=1.0, label=method)
        ax.set_title(f"Franka {task.capitalize()} trajectory, sigma={sigma:g}")
        ax.set_xlabel("Y (m)")
        ax.set_ylabel("Z (m)")
        ax.set_aspect("equal", adjustable="datalim")
        ax.grid(alpha=.25)
        ax.legend(fontsize=8, loc="best")
        ax = axes[1]
        time = np.arange(len(desired)) * .02
        for method, ee, targets in records:
            error = np.linalg.norm(ee - targets, axis=1)
            ax.plot(time[:len(error)], error, color=COLORS[method], linewidth=1.0, label=method)
        ax.set_title("End-effector position error")
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Error (m)")
        ax.grid(alpha=.25)
        ax.legend(fontsize=8, loc="best")
        tag = sigma_tag(sigma)
        suffix = "all_methods" if len(records) == len(methods) else "available_methods"
        fig.savefig(output / f"franka_{task}_sigma{tag}_{suffix}.png", dpi=220)
        fig.savefig(output / f"franka_{task}_sigma{tag}_{suffix}.pdf")
        plt.close(fig)


def main(args):
    baseline_root = Path(args.baseline_root)
    robust_root = Path(args.robust_root)
    output = Path(args.output)
    rows = write_report(parse_baselines(baseline_root) + parse_robust(robust_root), output)
    by_task = {}
    for row in rows:
        by_task.setdefault(row["task"], {}).setdefault(row["sigma"], set()).add(row["method"])
    # Plot only common sigma values so every curve in a panel is backed by data.
    for task, sigma_methods in by_task.items():
        common = [sigma for sigma, methods in sigma_methods.items()
                  if methods == set(BASELINE_METHODS.values()) | set(ROBUST_METHODS.values())]
        plot_task(task, sorted(common), baseline_root, robust_root, output)
        if args.plot_sigmas:
            requested = [sigma for sigma in args.plot_sigmas if sigma in sigma_methods]
            plot_task(task, requested, baseline_root, robust_root, output,
                      require_all=not args.allow_partial)
    print(f"Wrote {len(rows)} rows and plots to {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-root", type=Path, required=True)
    parser.add_argument("--robust-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--plot-sigmas", nargs="+", type=float, default=None,
                        help="Additional sigma values to plot when only a subset of methods exists")
    parser.add_argument("--allow-partial", action="store_true",
                        help="Plot available methods for --plot-sigmas")
    parsed = parser.parse_args()
    main(parsed)
