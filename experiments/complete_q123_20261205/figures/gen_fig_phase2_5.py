"""Reproducible vector figures from saved Phase 2.5 and dimension-audit results."""

import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/"reports/phase2_5"
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.family":"serif", "font.serif":["Times New Roman", "DejaVu Serif"],
    "font.size":8, "axes.titlesize":9, "legend.fontsize":7, "legend.frameon":False,
    "axes.spines.top":False, "axes.spines.right":False, "axes.grid":True,
    "grid.alpha":0.15, "pdf.fonttype":42, "savefig.dpi":300})


def save(fig, name):
    fig.savefig(OUT/(name+".pdf"), bbox_inches="tight")
    fig.savefig(OUT/(name+".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    rows = json.loads((ROOT/"results/duffing_independent_dimensions/curvature_all.json").read_text())
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.6), constrained_layout=True)
    hs, seed_values = [6,12,22,42], []
    for h in hs:
        seed_values.append([np.mean([r["amplification"] for r in rows
                            if r["h"]==h and r["seed"]==seed and r["sigma"]==0.01]) for seed in (11,23,37)])
    seed_values = np.array(seed_values)
    axes[0].errorbar(hs, seed_values.mean(1), yerr=seed_values.std(1), color="#0072B2", marker="o", capsize=3)
    for j in range(3):
        axes[0].scatter(hs, seed_values[:,j], color="#0072B2", alpha=0.35, s=10)
    axes[0].axhline(1, color="#555555", linestyle="--", linewidth=0.8)
    axes[0].set(xlabel="Independently trained lifting dimension h", ylabel="Raw second-moment amplification",
                title="Duffing / 3 paired training seeds", xticks=hs)
    for h, color in zip(hs, ("#0072B2", "#009E73", "#E69F00", "#D55E00")):
        sigmas = sorted({r["sigma"] for r in rows})
        values = [np.mean([r["tangent_remainder_second_moment"] for r in rows if r["h"]==h and r["sigma"]==sigma]) for sigma in sigmas]
        axes[1].loglog(sigmas, values, "o-", color=color, markersize=3, label="h=%d" % h)
    anchor = np.mean([r["tangent_remainder_second_moment"] for r in rows if r["h"]==22 and r["sigma"]==0.01])
    axes[1].loglog(sigmas, anchor*(np.array(sigmas)/0.01)**4, "--", color="#555555", linewidth=1, label=r"$\sigma^4$ guide")
    axes[1].set(xlabel=r"Physical noise standard deviation $\sigma$", ylabel="Tangent remainder second moment")
    axes[1].legend(ncol=2)
    save(fig, "duffing_independent_dimensions")

    # All points are a fixed physical test design. Ellipses show physical
    # residual moments, so they are comparable across learned coordinates.
    import sys
    sys.path.insert(0, str(ROOT))
    from envs import ScalarPlant, bounded_noise
    from models import NumpyModel, NumpyCovariance
    from training import load_mean, load_head
    import yaml
    cfg = yaml.safe_load((ROOT/"results/phase2_v2/evaluation_config.yaml").read_text())
    folder = ROOT/"results/phase2_v2/models/duffing/control-lifted/11"
    mean = load_mean(folder/"mean.pt")
    model = NumpyModel(mean)
    head = NumpyCovariance(load_head(folder, mean, "JacBlock", cfg))
    plant = ScalarPlant("duffing", cfg["systems"]["duffing"])
    fig, axes = plt.subplots(2, 2, figsize=(6.8, 5.0), constrained_layout=True)
    ellipse_records = []
    rng = np.random.default_rng(2026120601)
    points = np.array([[0,0], [0.25,-0.3], [0.6,0.5], [-0.8,0.2]])
    noise = bounded_noise(rng, (4096,2), plant.config["train_sigma"])
    for ax, x in zip(axes.ravel(), points):
        u = np.zeros(1)
        z = model.lift(x)
        prediction = model.predict(z,u)
        errors = plant.step(x,u)+noise-prediction[:2]
        process, _ = head.evaluate(model,z,u,prediction)
        ax.scatter(errors[::16,0],errors[::16,1],s=2,color="#999999",alpha=0.3)
        for center, covariance, color, label in ((np.zeros(2),process[:2,:2],"#0072B2","JacBlock 95%"),
                      (errors.mean(0),np.cov(errors,rowvar=False),"#D55E00","Empirical 95%")):
            eigen,basis = np.linalg.eigh(covariance)
            angle = np.degrees(np.arctan2(basis[1,-1],basis[0,-1]))
            widths = 2*np.sqrt(5.991464547*eigen[::-1])
            ax.add_patch(Ellipse(center,widths[0],widths[1],angle=angle,fill=False,color=color,linewidth=1.3,label=label))
        ax.axhline(0,color="#777777",lw=0.5);ax.axvline(0,color="#777777",lw=0.5)
        ax.set_aspect("equal",adjustable="datalim")
        ax.set_title("q=%.2f, dq=%.2f" % tuple(x))
        ax.set_xlabel("Position prediction residual")
        ax.set_ylabel("Velocity prediction residual")
        ax.legend(fontsize=6)
        ellipse_records.append(dict(x=x.tolist(),u=u.tolist(),sigma=plant.config["train_sigma"],
            empirical_mean=errors.mean(0).tolist(),empirical_covariance=np.cov(errors,rowvar=False).tolist(),
            predicted_covariance=process[:2,:2].tolist(),monte_carlo_samples=len(errors)))
    save(fig,"duffing_physical_covariance_ellipses")
    (OUT/"duffing_covariance_ellipse_data.json").write_text(json.dumps(ellipse_records,indent=2))

    path = ROOT/"results/phase2_5_panda/control_summary.json"
    if path.exists():
        rows = json.loads(path.read_text())
        colors = {"CC-KMPC":"#0072B2", "CC-KMPC-without-OOD":"#009E73", "Det-KMPC":"#555555", "Det-KMPC+Filter":"#E69F00"}
        fig, axes = plt.subplots(2, 2, figsize=(6.8, 4.4), constrained_layout=True)
        for j, task in enumerate(("eight", "star")):
            for method, color in colors.items():
                selected = sorted([r for r in rows if r["mode"]=="control-lifted" and r["task"]==task and r["method"]==method], key=lambda r:r["noise_multiplier"])
                xs = [r["noise_multiplier"] for r in selected]
                for i, metric in enumerate(("violation_pct", "angle_rmse")):
                    ys = [r[metric+"_mean"] for r in selected]
                    axes[i,j].plot(xs, ys, "o-", color=color, markersize=3, label=method)
                    for x, y, r in zip(xs, ys, selected):
                        if r["failed_episodes"] and y is not None:
                            axes[i,j].plot(x, y, "x", color="#D55E00", markersize=7)
                    axes[i,j].set_xticks([1,3])
            axes[0,j].set_title(task.capitalize()+" / Control-Lifted")
            axes[1,j].set_xlabel("Deployment noise multiplier")
        axes[0,0].set_ylabel("Any-face violation (%)")
        axes[1,0].set_ylabel("Joint angle RMSE (rad)")
        handles, labels = axes[0,0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="outside lower center", ncol=2, frameon=False)
        save(fig, "panda_control_prototype")

    path = ROOT/"results/phase2_5_panda/timing_all_methods.json"
    if path.exists():
        rows = json.loads(path.read_text())["rows"]
        fig, ax = plt.subplots(figsize=(6.8,2.6), constrained_layout=True)
        for j, (mode, color) in enumerate((("control-lifted", "#0072B2"),("bilinear", "#E69F00"))):
            selected = [next(r for r in rows if r["mode"]==mode and r["task"]==task and r["noise_multiplier"]==multiplier and r["method"]=="CC-KMPC")
                        for task in ("eight", "star") for multiplier in (1,3)]
            xs = np.arange(4)+(j-0.5)*0.34
            means = [r["complete_step_ms"]["mean"] if r["complete_step_ms"]["mean"] is not None else np.nan for r in selected]
            deviations = [r["complete_step_ms"]["std"] or 0 for r in selected]
            ax.bar(xs, means, width=0.31, yerr=deviations, color=color, label=mode, capsize=2)
            p95 = [r["complete_step_ms"]["p95"] if r["complete_step_ms"]["p95"] is not None else np.nan for r in selected]
            ax.scatter(xs,p95,color="#222222",marker="_",s=45,zorder=4)
        ax.axhline(2, color="#D55E00", linestyle="--", linewidth=1, label="2 ms")
        ax.set(xticks=np.arange(4), xticklabels=["Eight 1x", "Eight 3x", "Star 1x", "Star 3x"], ylabel="Complete control step (ms)")
        ax.legend(ncol=3)
        save(fig, "panda_single_thread_timing")
    path = ROOT/"results/phase2_5_panda/timing_common_observations.json"
    if path.exists():
        rows = json.loads(path.read_text())["rows"]
        fig, ax = plt.subplots(figsize=(6.8,2.6), constrained_layout=True)
        for j, (mode, color) in enumerate((("control-lifted", "#0072B2"),("bilinear", "#E69F00"))):
            selected = [next(r for r in rows if r["mode"]==mode and r["task"]==task and r["noise_multiplier"]==multiplier)
                        for task in ("eight", "star") for multiplier in (1,3)]
            xs = np.arange(4)+(j-0.5)*0.34
            means = [r["complete_step_ms"]["mean"] for r in selected]
            ax.bar(xs,means,width=0.31,color=color,label=mode)
            ax.scatter(xs,[r["complete_step_ms"]["p95"] for r in selected],color="#222222",marker="_",s=45,zorder=4)
        ax.axhline(2,color="#D55E00",linestyle="--",linewidth=1,label="2 ms")
        ax.set(xticks=np.arange(4),xticklabels=["Eight 1x","Eight 3x","Star 1x","Star 3x"],
               ylabel="Complete control step (ms)",yscale="log",title="Common observations / bars: mean, ticks: P95")
        ax.legend(ncol=3)
        save(fig,"panda_common_observation_timing")


if __name__ == "__main__":
    main()
