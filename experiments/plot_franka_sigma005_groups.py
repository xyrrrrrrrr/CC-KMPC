"""Plot Franka sigma=0.005 tracking for robust and legacy method groups.

The output follows the compact 2x2 layout: rows are the Eight and Star tasks;
columns are the Y-Z trajectory and end-effector position error.  A representative
trial is used for each method, matching the existing comparison figures.
"""
import argparse
from pathlib import Path

import numpy as np

from report_franka_comparison import (
    BASELINE_METHODS,
    COLORS,
    ROBUST_METHODS,
    baseline_path,
    robust_path,
)


SIGMA = 0.005
TASKS = ("eight", "star")
ROBUST_GROUP = tuple(ROBUST_METHODS.values())
BASELINE_GROUP = tuple(BASELINE_METHODS.values())
ALL_METHODS_ROBUST_FIRST = ROBUST_GROUP + BASELINE_GROUP
DISPLAY_NAMES = {
    "RKVAE-BILINEAR": "RKVAE-bilinear",
    "RKVAE-LIFTED": "RKVAE-lifted",
    "Tube Koopman MPC": "Tube Koopman",
}


def display_name(method):
    return DISPLAY_NAMES.get(method, method)


def load_trial(method, task, baseline_root, robust_root):
    if method in BASELINE_METHODS.values():
        path = baseline_path(baseline_root, method, task, SIGMA)
    else:
        path = robust_path(robust_root, method, task, SIGMA)
    trial = path / "trial_000.npz"
    if not trial.exists():
        raise FileNotFoundError(f"Missing representative rollout: {trial}")
    with np.load(trial) as data:
        if "ee" not in data or "targets" not in data:
            raise KeyError(f"{trial} does not contain ee/targets")
        ee = np.asarray(data["ee"])
        targets = np.asarray(data["targets"])
    length = min(len(ee), len(targets))
    if length < 2:
        raise ValueError(f"Rollout is too short: {trial}")
    return ee[:length], targets[:length]


def collect_all(baseline_root, robust_root):
    records = {}
    for task in TASKS:
        for method in (*BASELINE_GROUP, *ROBUST_GROUP):
            records[(task, method)] = load_trial(method, task, baseline_root, robust_root)
    return records


def axis_limits(records):
    limits = {}
    for task in TASKS:
        ys = []
        zs = []
        errors = []
        for method in (*BASELINE_GROUP, *ROBUST_GROUP):
            ee, targets = records[(task, method)]
            ys.extend([ee[:, 1], targets[:, 1]])
            zs.extend([ee[:, 2], targets[:, 2]])
            errors.append(np.linalg.norm(ee - targets, axis=1))
        y = np.concatenate(ys)
        z = np.concatenate(zs)
        e = np.concatenate(errors)

        def padded(values, fraction=0.06, minimum=0.01):
            low = float(np.min(values))
            high = float(np.max(values))
            margin = max((high - low) * fraction, minimum)
            return low - margin, high + margin

        limits[task] = {
            "y": padded(y),
            "z": padded(z),
            "error": (0.0, max(float(np.max(e)) * 1.06, 0.01)),
        }
    return limits


def plot_group(group_name, methods, records, limits, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    trial_count = 100 if group_name == "robust" else 10
    title = (
        "Franka sigma=0.005: four robust Koopman/classical methods"
        if group_name == "robust"
        else "Franka sigma=0.005: DKUC/RKVAE baseline methods"
    )
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle(f"{title} (representative trial 000; n={trial_count} per method)", fontsize=16)

    for row, task in enumerate(TASKS):
        ax = axes[row, 0]
        reference = records[(task, methods[0])][1]
        ax.plot(reference[:, 1], reference[:, 2], "k--", linewidth=1.8, label="Desired")
        for method in methods:
            ee, _ = records[(task, method)]
            ax.plot(ee[:, 1], ee[:, 2], color=COLORS[method], linewidth=1.15, label=method)
        ax.set_title(f"{task.capitalize()} trajectory")
        ax.set_xlabel("Y (m)")
        ax.set_ylabel("Z (m)")
        ax.set_xlim(*limits[task]["y"])
        ax.set_ylim(*limits[task]["z"])
        # Use the same physical subplot box as the error panels.
        ax.set_aspect("auto")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8, loc="best")

        ax = axes[row, 1]
        for method in methods:
            ee, targets = records[(task, method)]
            error = np.linalg.norm(ee - targets, axis=1)
            time = np.arange(len(error)) * 0.02
            ax.plot(time, error, color=COLORS[method], linewidth=1.15, label=method)
        ax.set_title(f"{task.capitalize()} end-effector position error")
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Error (m)")
        ax.set_ylim(*limits[task]["error"])
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8, loc="best")

    output.mkdir(parents=True, exist_ok=True)
    stem = output / f"franka_sigma0005_{group_name}_2x2"
    fig.savefig(stem.with_suffix(".png"), dpi=240)
    fig.savefig(stem.with_suffix(".pdf"))
    fig.savefig(stem.with_suffix(".svg"))
    plt.close(fig)
    return stem


def plot_all_methods(records, limits, output):
    """Plot both task rows with robust methods drawn before legacy baselines."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    methods = ALL_METHODS_ROBUST_FIRST
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    for row, task in enumerate(TASKS):
        ax = axes[row, 0]
        reference = records[(task, methods[0])][1]
        ax.plot(reference[:, 1], reference[:, 2], "k--", linewidth=1.8, label="Desired")
        for method in methods:
            ee, _ = records[(task, method)]
            ax.plot(ee[:, 1], ee[:, 2], color=COLORS[method], linewidth=1.1,
                    label=display_name(method))
        ax.set_title("Eight Tracking" if task == "eight" else "Star Tracking", fontsize=18)
        ax.set_xlabel("Y (m)", fontsize=14)
        ax.set_ylabel("Z (m)", fontsize=14)
        ax.set_xlim(*limits[task]["y"])
        ax.set_ylim(*limits[task]["z"])
        # Use the same physical subplot box as the error panels.
        ax.set_aspect("auto")
        ax.tick_params(axis="both", labelsize=14)
        ax.grid(alpha=0.25)

        ax = axes[row, 1]
        for method in methods:
            ee, targets = records[(task, method)]
            error = np.linalg.norm(ee - targets, axis=1)
            time = np.arange(len(error)) * 0.02
            ax.plot(time, error, color=COLORS[method], linewidth=1.1,
                    label=display_name(method))
        ax.set_title(
            "Eight End-Effector Position Error"
            if task == "eight" else "Star End-Effector Position Error",
            fontsize=18,
        )
        ax.set_xlabel("Time (s)", fontsize=14)
        ax.set_ylabel("Error (m)", fontsize=14)
        ax.set_ylim(*limits[task]["error"])
        ax.tick_params(axis="both", labelsize=14)
        ax.grid(alpha=0.25)
    # Use one legend for the whole figure so it does not obscure either task.
    handles, labels = axes[0, 0].get_legend_handles_labels()
    # Keep each cell the same physical size and reserve the bottom strip for
    # the shared legend.
    fig.subplots_adjust(left=0.07, right=0.98, top=0.96, bottom=0.14,
                        wspace=0.18, hspace=0.25)
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.0108),
               ncol=4, fontsize=14, frameon=True)

    output.mkdir(parents=True, exist_ok=True)
    stem = output / "franka_sigma0005_all_methods_robust_first_2x2"
    fig.savefig(stem.with_suffix(".png"), dpi=240)
    fig.savefig(stem.with_suffix(".pdf"))
    fig.savefig(stem.with_suffix(".svg"))
    plt.close(fig)
    return stem


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-root", type=Path, required=True)
    parser.add_argument("--robust-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    records = collect_all(args.baseline_root, args.robust_root)
    limits = axis_limits(records)
    # Keep the requested order explicit: all seven methods share one figure,
    # with robust methods rendered before the legacy baselines.
    stem = plot_all_methods(records, limits, args.output)
    print(f"Wrote combined figure: {stem}")


if __name__ == "__main__":
    main()
