"""Aggregate robust-controller evaluations and create comparison tables/plots.

The input is a ``run_robust_comparison.py`` output directory.  Only completed
trials contribute to cost and tracking metrics; completion and success rates are
always reported so failed rollouts are not hidden.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np


METRICS = (
    "completion_rate", "success_rate", "completed_cost_mean",
    "position_rmse_m", "final_norm", "median_latency_ms",
    "p95_latency_ms", "position_tail_rmse_m",
)


def summarize_one(path):
    data = json.loads((path / "metrics.json").read_text())
    trials = data.get("trials", [])
    complete = [row for row in trials if row.get("completed")]
    row = dict(data=data, method=None)
    methods = ("tube_mpc", "eso", "hinf", "ftsmc")
    row["method"] = next((name for name in methods if path.name.startswith(name + "_")), path.name)
    row["task_sigma"] = path.name[len(row["method"]) + 1:]
    row["system"] = data.get("training_config", {}).get("system")
    row["task"] = "regulation" if row["system"] == "damping" else data.get("config", {}).get("task")
    row["sigma"] = data.get("config", {}).get("sigma")
    row["trials"] = len(trials)
    row["completion_rate"] = float(data.get("completion_rate", 0.0))
    row["success_rate"] = data.get("success_rate")
    row["completed_cost_mean"] = data.get("completed_cost_mean")
    for metric in METRICS:
        if metric in ("completion_rate", "success_rate", "completed_cost_mean"):
            continue
        values = [r[metric] for r in complete if r.get(metric) is not None]
        row[metric] = float(np.mean(values)) if values else None
    return row


def write_outputs(root):
    rows = []
    for metrics in sorted(root.rglob("metrics.json")):
        try:
            rows.append(summarize_one(metrics.parent))
        except (KeyError, json.JSONDecodeError, OSError) as exc:
            raise ValueError(f"Cannot parse {metrics}: {exc}") from exc
    if not rows:
        raise ValueError(f"No metrics.json found under {root}")
    for row in rows:
        row.pop("data", None)
    fields = ["system", "method", "task", "sigma", "trials"] + list(METRICS[0:1]) + list(METRICS[1:])
    with (root / "summary.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    (root / "summary.json").write_text(json.dumps(rows, indent=2, allow_nan=False))

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        groups = sorted({(r["system"], r["task"]) for r in rows})
        for system, task in groups:
            subset = [r for r in rows if r["system"] == system and r["task"] == task]
            methods = sorted({r["method"] for r in subset})
            sigmas = sorted({r["sigma"] for r in subset})
            fig, axes = plt.subplots(1, 3, figsize=(13, 4), constrained_layout=True)
            for method in methods:
                values = [next((r for r in subset if r["method"] == method and r["sigma"] == sigma), None) for sigma in sigmas]
                axes[0].plot(sigmas, [100 * (r["completion_rate"] if r else np.nan) for r in values], marker="o", label=method)
                axes[1].plot(sigmas, [r["completed_cost_mean"] if r else np.nan for r in values], marker="o", label=method)
                metric = "position_rmse_m" if system == "franka" else "final_norm"
                axes[2].plot(sigmas, [r[metric] if r else np.nan for r in values], marker="o", label=method)
            axes[0].set_ylabel("Completion rate (%)")
            axes[1].set_ylabel("Mean cost")
            axes[2].set_ylabel("EE RMSE (m)" if system == "franka" else "Final state norm")
            for ax in axes:
                ax.set_xlabel("Process-noise sigma")
                ax.grid(alpha=.25)
                ax.legend(fontsize=8)
            fig.suptitle(f"Robust controller comparison: {system} / {task}")
            fig.savefig(root / f"summary_{system}_{task}.png", dpi=180)
            plt.close(fig)
    except ImportError:
        pass
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    rows = write_outputs(args.root)
    print(f"Wrote {len(rows)} evaluation groups to {args.root / 'summary.json'}")
