"""Draw the measured wall risk and RMSE curves across the full kappa grid."""

import argparse
from itertools import product
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import pandas as pd


STYLES = {
    "Const-Cov": ("#242424", "s", "-", "Const-Cov"),
    "JacBlock-Diag": ("#008568", "^", "-", "JacBlock-Diag"),
    "JacBlock-LRD": ("#C65300", "o", "-", "JacBlock-LRD"),
    "JacBlock-LRD-q3": ("#C65300", "o", "-", "JacBlock-LRD"),
    "Const-Cov+Shift": ("#242424", "P", "--", "Const-Cov+Shift"),
    "JacBlock-LRD+Shift": ("#C65300", "D", "--", "JacBlock-LRD+Shift"),
    "JacBlock-LRD-q3+Shift": ("#C65300", "D", "--", "JacBlock-LRD+Shift"),
}


def plot(frame, scenario, title, output):
    selected = frame[frame.scenario.eq(scenario)]
    pendulum = scenario == "1A"
    factor = 1000
    unit = "mrad" if pendulum else "mm"
    fig, axes = plt.subplots(4, 2, figsize=(7.6, 8.3))
    fig.suptitle(title, y=.984, fontsize=11)
    modes = {"bilinear": "Bilinear", "control-lifted": "Control-lifted"}
    for col, sigma in enumerate((.001, .005)):
        for row, (mode, metric) in enumerate(product(modes, ("quiet_rmse", "rmse"))):
            ax = axes[row, col]
            panel = selected[selected.sigma.eq(sigma) & selected["mode"].eq(mode)]
            for method, values in panel.groupby("method"):
                color, marker, line, _ = STYLES[method]
                values = values.sort_values("kappa")
                ax.plot(values.noisy_risk_pct, factor*values[metric], color=color, marker=marker,
                        linestyle=line, linewidth=1.15, markersize=4.5, alpha=.88,
                        markerfacecolor="white" if method.startswith("Const") else color)
            ax.axvline(5, color="0.55", linewidth=.8, linestyle=":")
            ax.set_xlim(right=max(ax.get_xlim()[1], 5.3))
            ax.set_title(f"{modes[mode]}  ·  $\\sigma_v={sigma:g}$", loc="left", fontsize=9)
            if col == 0:
                ax.set_ylabel(f"{'Quiet-wall' if metric == 'quiet_rmse' else 'Overall'} RMSE ({unit})")
            if row == 3:
                ax.set_xlabel("Noisy-wall violation (%)")
            ax.xaxis.set_major_locator(MaxNLocator(5))
            ax.yaxis.set_major_locator(MaxNLocator(5))
    legend = []
    for method in ("Const-Cov", "JacBlock-Diag", "JacBlock-LRD", "Const-Cov+Shift", "JacBlock-LRD+Shift"):
        color, shape, line, label = STYLES[method]
        legend.append(Line2D([], [], color=color, marker=shape, linestyle=line, label=label, markersize=4.5))
    fig.legend(handles=legend, ncol=3, loc="upper center", bbox_to_anchor=(.5, .957), frameon=False)
    fig.tight_layout(rect=(0, 0, 1., .891), h_pad=1.2, w_pad=1.5)
    stem = f"matched_safety_{scenario}"
    for suffix in ("pdf", "png"):
        fig.savefig(output / f"{stem}.{suffix}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 8, "pdf.fonttype": 42,
                         "axes.spines.right": False, "axes.spines.top": False,
                         "axes.grid": True, "grid.alpha": .14})
    frame = pd.read_csv(args.output / "tables" / "wall_pareto.csv")
    folder = args.output / "plots"
    folder.mkdir(exist_ok=True)
    plot(frame, "1A", "Inverted pendulum  ·  Wall 1A", folder)
    plot(frame, "eight-2B", "Franka Eight  ·  Oblique wall 2B  ·  LRD rank 3", folder)


if __name__ == "__main__":
    main()
