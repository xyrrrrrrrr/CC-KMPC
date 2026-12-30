"""Summarize paired Franka experiments and verify their saved trajectories."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from feasibility import Study, METHODS, ROOT, CHECKPOINT, ETA, sha, write_json

LABELS = {"none": "No compensation", "fixed_eta001": "Fixed 0.01",
          "fixed_eta0002": "Fixed 0.002", "fixed_eta005": "Fixed 0.05",
          "static": "Static variance", "innovation": "State variance"}
METRICS = ["position_rmse_m", "cost", "input_jitter_rms", "input_energy",
           "position_p95_m", "position_max_m", "joint_rmse_rad"]


def paired(a, b):
    assert [r["seed"] for r in a["rows"]] == [r["seed"] for r in b["rows"]]
    rng = np.random.default_rng(25112530)
    ix = rng.integers(0, len(a["rows"]), (5000, len(a["rows"])))
    result = {}
    for key in METRICS:
        av, bv = [np.array([r[key] for r in g["rows"]]) for g in [a, b]]
        delta = av-bv
        result[key] = {"mean_difference": float(delta.mean()),
                       "relative_change_percent": float(100*(av.mean()/bv.mean()-1)),
                       "bootstrap_95pct": np.quantile(delta[ix].mean(axis=1), [.025, .975]).tolist(),
                       "better_trials": int(np.sum(delta < 0)), "trials": len(delta)}
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output", required=True, type=Path)
    args = p.parse_args()
    out = args.output
    groups, summary = {}, []
    for task in ["eight", "star"]:
        for method in METHODS:
            g = json.loads((out/"test"/method/task/"metrics.json").read_text())
            groups[task, method] = g
            summary.append({"method_name": method, **{k:v for k,v in g.items() if k != "rows"}})
    write_json(out/"test_summary.json", summary)
    comparisons = []
    for task in ["eight", "star"]:
        for base in ["fixed_eta001", "static", "fixed_eta0002", "none"]:
            comparisons.append({"task":task,"method":"innovation","baseline":base,
                                "paired":paired(groups[task,"innovation"], groups[task,base])})
    write_json(out/"paired_comparisons.json", comparisons)
    cols = ["task", "method_name", "trials", "completion_percent", "position_rmse_m_mean",
            "cost_mean", "input_jitter_rms_mean", "input_energy_mean", "correction_rms_mean"]
    with (out/"comparison.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in summary:
            w.writerow({k:r[k] for k in cols})

    study = Study(out)
    study.load_head()
    checks = {"paired_initial_state":True, "paired_reference":True, "paired_noise":True,
              "zero_initial_compensation":True, "input_limit":True, "rollouts_checked":0}
    mechanism = []
    for task in ["eight", "star"]:
        for method in METHODS:
            physical_ratio, weight_spread, correction_rms, input_rms, weight_mean = [], [], [], [], []
            for j in range(groups[task,method]["trials"]):
                with np.load(out/"test"/"fixed_eta001"/task/f"trial_{j:03d}.npz") as b, \
                     np.load(out/"test"/method/task/f"trial_{j:03d}.npz") as a:
                    checks["paired_initial_state"] &= bool(np.array_equal(a["states"][0], b["states"][0]))
                    checks["paired_reference"] &= bool(np.array_equal(a["references"], b["references"]))
                    checks["paired_noise"] &= bool(np.array_equal(a["noise"], b["noise"]))
                    checks["zero_initial_compensation"] &= bool(np.max(abs(a["correction"][0])) == 0.)
                    checks["input_limit"] &= bool(np.max(abs(a["controls"])) <= .3+1e-12)
                    checks["rollouts_checked"] += 1
                    gx = study.encode(a["states"][:-1])[1]
                    correction = study.input_scale/gx*a["correction"]
                    crms, urms = np.sqrt(np.mean(correction**2)), np.sqrt(np.mean(a["controls"]**2))
                    correction_rms.append(float(crms)); input_rms.append(float(urms))
                    physical_ratio.append(float(crms/urms))
                    weight_spread.append(float(np.std(a["weights"][1:,study.n:],axis=0).mean()))
                    weight_mean.append(a["weights"][1:].mean(axis=0))
            mechanism.append({"task":task, "method":method,
                "preclipping_physical_correction_rms":float(np.mean(correction_rms)),
                "actual_input_rms":float(np.mean(input_rms)),
                "correction_to_input_rms_ratio":float(np.mean(physical_ratio)),
                "latent_weight_temporal_std_mean":float(np.mean(weight_spread)),
                "weight_mean_by_coordinate":np.mean(weight_mean,axis=0).tolist()})
    write_json(out/"trajectory_checks.json", checks)
    assert all(checks[k] for k in checks if k != "rollouts_checked"), checks
    write_json(out/"compensation_magnitude.json", mechanism)

    selected = json.loads((out/"controller_selection.json").read_text())["selected"]
    injection = []
    with np.load(out/"calibration_test.npz") as data:
        physical = -ETA*np.einsum("mh,arh->arm",study.Binv[:,:study.n],data["innovation"][:,:,:study.n])
        latent = -ETA*np.einsum("mh,arh->arm",study.Binv[:,study.n:],data["innovation"][:,:,study.n:])
        decomposition = {
            "physical_coordinate_variance_fraction":float(data["empirical_var"][:,:study.n].sum()/data["empirical_var"].sum()),
            "physical_input_energy":float(np.mean(np.sum(physical**2,axis=-1))),
            "latent_input_energy":float(np.mean(np.sum(latent**2,axis=-1))),
            "cross_energy":float(2*np.mean(np.sum(physical*latent,axis=-1))),
            "note":"Physical and learned coordinates are correlated; input energy includes the cross term"}
        for method in ["fixed", "static", "innovation"]:
            weight = 1/(1+selected.get(method, 0.)/study.d_ref*study.variance(method,data["features"]))
            xi = -ETA*np.einsum("mh,arh->arm",study.Binv,data["innovation"]*weight[:,None,:])
            injection.append({"method":method,
                "lifted_input_innovation_energy":float(np.mean(np.sum(xi**2,axis=-1))),
                "note":"Fixed held-out centered innovations, before saturation; eta=0.01"})
    write_json(out/"noise_injection.json", injection)
    write_json(out/"innovation_decomposition.json", decomposition)
    protocol = json.loads((out/"protocol.json").read_text())
    integrity = {f:sha(ROOT/f)==v for f,v in protocol["source_sha256"].items()}
    integrity["checkpoint_unchanged"] = sha(CHECKPOINT)==protocol["checkpoint_sha256"]
    integrity["experiment_script_matches_protocol"] = sha(Path(__file__).with_name("feasibility.py"))==protocol["script_sha256"]
    write_json(out/"source_integrity.json", integrity)
    assert all(integrity.values()), integrity
    study.system.close()

    plt.rcParams.update({"font.family":"DejaVu Sans", "font.size":9,
                         "axes.spines.top":False,"axes.spines.right":False,
                         "pdf.fonttype":42,"ps.fonttype":42})
    colors = ["#9b9b9b","#41699b","#82a9c5","#c47c65","#bc9e55","#318c83"]
    fig, axes = plt.subplots(2,3,figsize=(11.2,6),layout="constrained")
    for row,task in enumerate(["eight","star"]):
        for col,(metric,mult,title) in enumerate([("position_rmse_m",1000,"EE tracking RMSE (mm)"),
                                                ("cost",1,"Physical quadratic cost"),
                                                ("input_jitter_rms",1,"Command increment RMS (rad/s)")]):
            means = [groups[task,m][metric+"_mean"]*mult for m in METHODS]
            sd = [groups[task,m][metric+"_std"]*mult for m in METHODS]
            ax=axes[row,col]
            ax.bar(np.arange(len(METHODS)),means,yerr=sd,color=colors,capsize=2)
            ax.set_xticks(np.arange(len(METHODS)),[LABELS[m] for m in METHODS],rotation=35,ha="right")
            ax.set_title(task.title()+": "+title)
            ax.set_ylim(bottom=0)
            ax.grid(axis="y",alpha=.2)
            ax.set_axisbelow(True)
    fig.suptitle("Franka: 10 paired 60 s trials per method and path; process noise sigma = 0.005\nBars: mean; whiskers: trial standard deviation",fontsize=10)
    for ext in ["png","pdf"]:
        fig.savefig(out/f"control_comparison.{ext}",dpi=200)
    plt.close(fig)

    fig,axes=plt.subplots(1,2,figsize=(8,3.6),layout="constrained")
    for ax,task in zip(axes,["eight","star"]):
        for method,color in [("fixed_eta001",colors[1]),("innovation",colors[-1])]:
            with np.load(out/"test"/method/task/"trial_000.npz") as a:
                ax.plot(a["ee"][:,1],a["ee"][:,2],color=color,lw=.65,alpha=.85,label=LABELS[method])
                target=a["targets"]
        ax.plot(target[:,1],target[:,2],color="black",ls="--",lw=.9,label="Reference")
        ax.set(xlabel="y (m)",ylabel="z (m)",title=task.title()+"; seed 10001",aspect="equal")
        ax.legend(fontsize=7)
    for ext in ["png","pdf"]:
        fig.savefig(out/f"example_paths.{ext}",dpi=200)
    plt.close(fig)
    print(json.dumps({"checks":checks,"integrity":integrity,"summary":summary,"paired":comparisons},indent=2))


if __name__ == "__main__":
    main()
