"""Export safety--accuracy fronts and held-out calibration differences."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd

from experiments.route1_heteroscedastic.closed_loop import FRONTIER_CASES, METHODS
from experiments.route1_heteroscedastic.make_data import BACKGROUNDS
from scenarios import KAPPA


LABELS = {
    "Det-MPC": ("#777777", "x", ":"),
    "Const-Cov": ("#222222", "s", "-"),
    "BlackBox-LRD": ("#0072B2", "D", "-"),
    "JacBlock-Diag": ("#009E73", "^", "-"),
    "JacBlock-LRD": ("#D55E00", "o", "-"),
    "Const-Cov+Shift": ("#222222", "s", "--"),
    "JacBlock-LRD+Shift": ("#D55E00", "o", "--"),
}


def save(figure: plt.Figure, output: Path, name: str) -> None:
    for kind in ("pdf", "png"):
        figure.savefig(output / f"{name}.{kind}", dpi=300, bbox_inches="tight")
    plt.close(figure)


def plot_fronts(points: pd.DataFrame, output: Path) -> None:
    figure, axs = plt.subplots(len(FRONTIER_CASES), 2, figsize=(7.2, 10.6))
    for r, (scenario, mode) in enumerate(FRONTIER_CASES):
        for c, sigma in enumerate(BACKGROUNDS):
            ax = axs[r, c]
            subset = points[(points.scenario == scenario) & (points["mode"] == mode) & (points.sigma == sigma)]
            factor = 1000. if scenario != "1A" else 1.
            for method in METHODS:
                group = subset[subset.method == method].sort_values("kappa")
                if group.empty:
                    continue
                color, marker, line = LABELS[method]
                x, y = group.boundary_violation_pct, factor * group.rmse
                ax.plot(x, y, color=color, marker=marker, linestyle=line, markersize=3.7, lw=1.15, alpha=.9)
                selected = np.isclose(group.kappa, KAPPA)
                if selected.any():
                    ax.scatter(x[selected], y[selected], s=24, facecolors="none", marker=marker,
                               edgecolors=color, linewidths=.72, zorder=4)
            ax.axvline(5., color="#999999", lw=.8, linestyle=":")
            label = f"{scenario} · {'Bilinear' if mode == 'bilinear' else 'Control-lifted'}"
            ax.set_title(label if r else f"{label}\nBackground noise {sigma:.3f}", loc="left", pad=5)
            ax.xaxis.set_major_locator(MaxNLocator(5))
            ax.yaxis.set_major_locator(MaxNLocator(5))
            if c == 0:
                ax.set_ylabel("Angle RMSE (rad)" if r < 2 else "Position RMSE (mm)")
            if r == len(FRONTIER_CASES) - 1:
                ax.set_xlabel("Boundary-step violation (%)")
    handles = [
        Line2D([], [], color=LABELS[method][0], marker=LABELS[method][1], linestyle=LABELS[method][2],
               markersize=4, label=method)
        for method in METHODS
    ]
    figure.legend(handles=handles, ncol=4, loc="upper center", frameon=False, bbox_to_anchor=(.5, 1.005))
    figure.tight_layout(rect=(0, 0, 1, .945), h_pad=1.65, w_pad=2.1)
    save(figure, output, "safety_accuracy_pareto")


def plot_calibration(differences: pd.DataFrame, output: Path) -> None:
    pooled = differences[differences.model_seed.isna() & (differences.group == "heldout")]
    base_pair = pooled[(pooled.method == "JacBlock-LRD") & (pooled.baseline == "Const-Cov")]
    plus_pair = pooled[(pooled.method == "JacBlock-LRD+Shift") & (pooled.baseline == "Const-Cov+Shift")]
    series = [
        (base_pair[base_pair.noise == BACKGROUNDS[0]], "Nominal", "#0072B2", -.23),
        (base_pair[base_pair.noise == BACKGROUNDS[-1]], "OOD", "#009E73", 0.),
        (plus_pair, "OOD, both shifted", "#D55E00", .23),
    ]
    cases = [("pendulum", "bilinear"), ("pendulum", "control-lifted"),
             ("franka", "bilinear"), ("franka", "control-lifted")]
    ticks = np.arange(len(cases))
    titles = ["Physical NLL", "Centered physical NLL", "Lifted NLL"]
    metrics = ["physical_nll", "centered_physical_nll", "lifted_nll"]
    figure, axs = plt.subplots(2, 3, figsize=(9.5, 4.9))
    for i, horizon in enumerate((1, 5)):
        for j, (metric, title) in enumerate(zip(metrics, titles)):
            ax = axs[i, j]
            for pair, label, color, offset in series:
                sub = pair[(pair.metric == metric) & (pair.horizon == horizon)].set_index(["system", "mode"]).loc[cases]
                value = sub["mean"].to_numpy()
                endpoints = np.vstack((value - sub.ci95_low, sub.ci95_high - value))
                ax.errorbar(ticks + offset, value, yerr=np.maximum(0., endpoints), fmt="o",
                            color=color, capsize=2, ms=3.5, lw=.9, label=label)
            ax.axhline(0., color="#555555", lw=.85)
            ax.set_title(f"{title} · $H={horizon}$", loc="left")
            ax.set_xticks(ticks, ("Pend.\nBil.", "Pend.\nLift.", "Panda\nBil.", "Panda\nLift."))
            ax.yaxis.set_major_locator(MaxNLocator(5))
            if j == 0:
                ax.set_ylabel("JacBlock-LRD − Const-Cov")
    handles, labels = axs[0, 0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(.5, 1.015))
    figure.tight_layout(rect=(0, 0, 1, .925), h_pad=1.25, w_pad=1.4)
    save(figure, output, "calibration_nll")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    plt.rcParams.update({
        "font.family": "DejaVu Serif", "font.size": 8.2, "axes.titlesize": 9.2,
        "axes.labelsize": 8.6, "legend.fontsize": 8, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "axes.grid.axis": "y", "grid.alpha": .23, "pdf.fonttype": 42,
    })
    root = args.output
    output = root / "plots"
    output.mkdir(exist_ok=True)
    plot_fronts(pd.read_csv(root / "tables" / "pareto_points.csv"), output)
    plot_calibration(pd.read_csv(root / "tables" / "calibration_paired.csv"), output)


if __name__ == "__main__":
    main()
