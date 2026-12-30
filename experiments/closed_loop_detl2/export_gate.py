"""Export the Step 0 measurements, diagnostics, and trajectory figure."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def write_csv(path, rows):
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def export_tables(output, step0, diagnostics):
    dest = output / "tables"
    dest.mkdir(exist_ok=True)
    write_csv(dest / "dare.csv", step0["dare"])
    write_csv(dest / "step0_episodes.csv", step0["episodes"])
    write_csv(dest / "local_stability.csv", diagnostics["linearization"])
    write_csv(dest / "reference_velocity_probe.csv", diagnostics["velocity_reference_probe"])
    names = ("rollout_jacobians_covariance", "backward_lqt", "total")
    write_csv(dest / "cpu_latency.csv", [
        dict(mode=r["mode"], variant=r["variant"], n=r["measured"], warmups=r["warmups"],
             **{f"{name}_{key}_ms": r[key][i] for i, name in enumerate(names)
                for key in ("mean", "std", "p95")})
        for r in diagnostics["latency"]
    ])


def subplot_curve(ax, traces, targets, rows, system):
    methods = (("Nominal-LQT", "#1D6E96", "-"), ("Inf-LQR", "#BE5936", "--"))
    for method, color, style in methods:
        runs = []
        for row in rows:
            if row["variant"] != method:
                continue
            prefix = "__".join(map(str, (row["system"], row["mode"], method, row["seed"], row["rollout"])))
            if system == "pendulum":
                angle = traces[prefix+"__states"][1:, 0] * np.pi
                error = (angle + np.pi) % (2 * np.pi) - np.pi
            else:
                error = np.linalg.norm(traces[prefix+"__ee"][1:] - targets[1:], axis=1)
            runs.append(error)
        rms = np.sqrt(np.mean(np.square(runs), axis=0))
        ax.plot(.02 * np.arange(1, len(rms) + 1), rms, color=color, ls=style, label=method, lw=1.75)


def make_figure(output, step0):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.titleweight": "bold", "pdf.fonttype": 42})
    fig, axes = plt.subplots(2, 2, figsize=(8.6, 5.9), sharey="row")
    fig.subplots_adjust(left=.105, right=.975, bottom=.15, top=.85, wspace=.17, hspace=.48)
    fig.suptitle("Zero-noise baseline check", fontsize=16., weight="bold",
                 ha="left", x=.105, y=.966, color="#182537")
    fig.text(.105, .913, "Det-L2 models with the DARE terminal weight  |  Nominal horizon H = 5",
             color="#486079", fontsize=9.4)
    with (np.load(output / "step0_traces.npz") as traces,
          np.load(output / "references.npz") as refs):
        for r, system in enumerate(("pendulum", "franka")):
            for c, mode in enumerate(("bilinear", "control-lifted")):
                ax = axes[r, c]
                rows = [d for d in step0["episodes"] if d["system"] == system and d["mode"] == mode]
                subplot_curve(ax, traces, refs["eight_targets"], rows, system)
                title = "Inverted pendulum" if system == "pendulum" else "Franka Eight"
                ax.set_title(f"{title}  /  {mode}", loc="left", fontsize=9.5, color="#182537")
                ax.set_xlabel("Time (s)")
                ax.grid(axis="y", color="#D9E3EC", linewidth=.7)
                ax.spines[["bottom", "left"]].set_color("#BDCAD6")
                if system == "pendulum":
                    ax.set_xlim(0., 4.)
                    ax.set_ylim(0., 3.3)
                    ax.axvspan(3.62, 4., color="#D9E3EC", alpha=.45, zorder=0)
                else:
                    ax.set_xlim(0., 60.)
                    ax.set_ylim(0., 1.4)
        axes[0, 0].set_ylabel("Angle RMS across 10 seeds (rad)")
        axes[1, 0].set_ylabel("End-effector error (m)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower left", bbox_to_anchor=(.096, .029),
               frameon=False, ncol=2, fontsize=9.2)
    for suffix in ("pdf", "png"):
        fig.savefig(output / f"step0_trajectories.{suffix}", dpi=300, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    step0 = json.loads((args.output / "step0.json").read_text(encoding="utf-8"))
    diagnostic = json.loads((args.output / "gate_diagnostics.json").read_text(encoding="utf-8"))
    assert len(step0["dare"]) == 4 and len(step0["episodes"]) == 44
    assert len(diagnostic["latency"]) == 4 and len(diagnostic["linearization"]) == 4
    export_tables(args.output, step0, diagnostic)
    make_figure(args.output, step0)


if __name__ == "__main__":
    main()
