"""Plot the sampled and seed-aggregated trajectories saved by the benchmark."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from run_benchmark import BASE, FULL, NOMINAL, PHYS, QUADRATIC, SHIFT

STYLES = {
    PHYS: ("#666666", (0, (4, 2, 1, 2))),
    NOMINAL: ("#0072B2", "--"),
    QUADRATIC: ("#009E73", (0, (5, 2))),
    FULL: ("#D55E00", "-"),
    SHIFT: ("#8064A2", (0, (1, 1.5))),
}
MODES = ("bilinear", "control-lifted")
SIGMAS = (0., .002, .003, .005)
JOINT_TASKS = ("eight", "star")


def read_trajectories(root, task, mode, sigma, variant, field, first_seed=False):
    pattern = f"{task}__{mode}__{sigma:.3f}__{variant}__closed_loop__*.npz"
    files = sorted((root/"shards").glob(pattern))
    if first_seed:
        files = files[:1]
    result = []
    for path in files:
        with np.load(path) as archive:
            assert np.isfinite(archive[field]).all()
            result.append(archive[field][:1] if first_seed else archive[field])
    return np.concatenate(result) if result else None


def save(fig, root, name):
    fig.savefig(root/"plots"/(name+".pdf"), bbox_inches="tight")
    fig.savefig(root/"plots"/(name+".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def legend(fig, extra=None):
    handles = [Line2D([0], [0], color=color, linestyle=style, label=method)
               for method, (color, style) in STYLES.items()]
    if extra is not None:
        handles.insert(0, extra)
    fig.legend(handles=handles, loc="outside lower center", ncols=len(handles))


def plot_pendulum(root):
    fig, axes = plt.subplots(2, 4, figsize=(10.5, 4.65), sharex=True, sharey=True, layout="constrained")
    for row, mode in enumerate(MODES):
        for col, sigma in enumerate(SIGMAS):
            ax = axes[row, col]
            for variant in (*BASE, SHIFT):
                states = read_trajectories(root, "pendulum", mode, sigma, variant, "states")
                if states is None:
                    continue
                theta = np.abs((states[:, :, 0]*np.pi+np.pi)%(2*np.pi)-np.pi)
                q1, mid, q3 = np.quantile(theta, [.25,.5,.75], axis=0)
                t = np.arange(theta.shape[1])*.02
                color, style = STYLES[variant]
                if variant in (NOMINAL, FULL):
                    ax.fill_between(t, np.maximum(q1,1e-5), np.maximum(q3,1e-5), color=color, alpha=.10)
                ax.plot(t, np.maximum(mid,1e-5), color=color, linestyle=style)
            ax.set_yscale("log")
            ax.set_title(f"{mode}, $\\sigma_v$={sigma:g}")
            if col == 0:
                ax.set_ylabel(r"$|\theta|$ (rad)")
            if row == 1:
                ax.set_xlabel("Time (s)")
    fig.suptitle("Inverted pendulum | median absolute angle across 100 paired seeds")
    legend(fig)
    save(fig, root, "pendulum_angle_trajectories")


def plot_franka_error(root, references, sigmas):
    fig, axes = plt.subplots(4, len(sigmas), figsize=(10.5, 7.4), sharex=True, sharey=True, layout="constrained")
    for row, (task, mode) in enumerate((task, mode) for task in JOINT_TASKS for mode in MODES):
        for col, sigma in enumerate(sigmas):
            ax = axes[row, col]
            target = references[task]
            if row == 0:
                ax.set_title(f"$\\sigma_v$={sigma:g}")
            for variant in (*BASE, SHIFT):
                ee = read_trajectories(root, task, mode, sigma, variant, "ee")
                if ee is None:
                    continue
                norm = 100*np.linalg.norm(ee - target, axis=-1)
                mid = np.median(norm, axis=0)
                t = np.arange(len(mid))*.02
                color, style = STYLES[variant]
                ax.plot(t, mid, color=color, linestyle=style)
            if col == 0:
                ax.set_ylabel("EE error (cm)")
                ax.text(.025, .96, f"{task.title()} ? {mode}", va="top", transform=ax.transAxes, fontsize=7.5)
            if row == len(axes) - 1:
                ax.set_xlabel("Time (s)")
    fig.suptitle("Franka trajectory tracking | median position error across 5 paired seeds")
    legend(fig)
    save(fig, root, "franka_tracking_error")


def plot_franka_paths(root, references):
    fig, axes = plt.subplots(2, 2, figsize=(8.0, 7.15), layout="constrained")
    for row, task in enumerate(JOINT_TASKS):
        refs = references[task]
        dims = np.sort(np.argsort(np.ptp(refs, axis=0))[-2:])
        for col, mode in enumerate(MODES):
            ax = axes[row, col]
            ax.set_title(f"{task.title()}, {mode}")
            ax.plot(*(refs[:, dims].T), color="#171717", linewidth=2., linestyle=":", zorder=3)
            for variant in (*BASE, SHIFT):
                ee = read_trajectories(root, task, mode, .005, variant, "ee", first_seed=True)[0]
                color, style = STYLES[variant]
                ax.plot(*(ee[:, dims].T), color=color, linestyle=style)
            ax.set_xlabel(f"{'XYZ'[dims[0]]} (m)")
            ax.set_ylabel(f"{'XYZ'[dims[1]]} (m)")
            ax.set_aspect("equal", adjustable="box")
    fig.suptitle(r"Franka end-effector paths | $\sigma_v=0.005$, paired seed 26112621")
    legend(fig, Line2D([0], [0], color="#171717", linestyle=":", label="Reference"))
    save(fig, root, "franka_cartesian_paths")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prior", type=Path, required=True)
    args = parser.parse_args()
    plt.rcParams.update({
        "font.family":"serif", "font.serif":["DejaVu Serif"], "font.size":9,
        "axes.titlesize":9, "axes.labelsize":9, "legend.fontsize":8, "legend.frameon":False,
        "axes.spines.top":False, "axes.spines.right":False, "axes.grid":True, "grid.alpha":.18,
        "lines.linewidth":1.2, "pdf.fonttype":42, "ps.fonttype":42,
    })
    (args.output/"plots").mkdir(exist_ok=True)
    with np.load(args.prior/"references.npz") as archive:
        refs = {task:archive[task+"_targets"] for task in JOINT_TASKS}
    sigmas = [sigma for sigma in SIGMAS if any((args.output/"shards").glob(f"star__*__{sigma:.3f}__*.npz"))]
    plot_pendulum(args.output)
    plot_franka_error(args.output, refs, sigmas)
    plot_franka_paths(args.output, refs)


if __name__ == "__main__":
    main()

