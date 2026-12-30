"""Paired noise-level comparisons, covariance scaling checks, and plots."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from feasibility import Study, METHODS, ETA, write_json, sha
from diagnose import paired, LABELS
from noise_sweep import sigma_tag, verify_frozen


def folder_for(base, sigma):
    return base if sigma==.005 else base/"noise_sweep"/sigma_tag(sigma)


def summarize(base, sigmas):
    out=base/"noise_sweep"
    groups, summary, comparisons = {}, [], []
    for sigma in sigmas:
        folder=folder_for(base,sigma)
        for task in ["eight","star"]:
            for method in METHODS:
                g=json.loads((folder/"test"/method/task/"metrics.json").read_text())
                assert g["sigma"]==sigma
                groups[sigma,task,method]=g
                summary.append({"method_name":method,**{k:v for k,v in g.items() if k!="rows"}})
            for baseline in ["fixed_eta001","static","fixed_eta0002","none","fixed_eta005"]:
                comparisons.append({"sigma":sigma,"task":task,"method":"innovation","baseline":baseline,
                    "paired":paired(groups[sigma,task,"innovation"],groups[sigma,task,baseline])})
    write_json(out/"summary.json",summary)
    write_json(out/"paired_comparisons.json",comparisons)
    cols=["sigma","task","method_name","trials","completion_percent","position_rmse_m_mean",
          "cost_mean","input_jitter_rms_mean","saturation_fraction_mean","correction_rms_mean"]
    with (out/"comparison.csv").open("w",newline="",encoding="utf-8-sig") as f:
        w=csv.DictWriter(f,fieldnames=cols); w.writeheader()
        for r in summary:
            w.writerow({k:r[k] for k in cols})
    return groups


def inspect_trajectories(base,study,groups,sigmas):
    checks={"same_initial_states":True,"same_references":True,"same_noise_per_method":True,
            "same_standard_normal_draws_across_sigma":True,"zero_initial_correction":True,
            "input_limits":True,"all_completed":True,"rollouts_checked":0}
    magnitude=[]
    for sigma in sigmas:
        folder=folder_for(base,sigma)
        for task in ["eight","star"]:
            for method in METHODS:
                ratios, correction_rms, input_rms, physical_weights, latent_weight_std=[],[],[],[],[]
                g=groups[sigma,task,method]
                for j in range(g["trials"]):
                    with np.load(folder/"test"/method/task/f"trial_{j:03d}.npz") as a, \
                         np.load(folder/"test"/"fixed_eta001"/task/f"trial_{j:03d}.npz") as b, \
                         np.load(base/"test"/"fixed_eta001"/task/f"trial_{j:03d}.npz") as initial:
                        checks["same_initial_states"] &= bool(np.array_equal(a["states"][0],b["states"][0]) and np.array_equal(a["states"][0],initial["states"][0]))
                        checks["same_references"] &= bool(np.array_equal(a["references"],b["references"]) and np.array_equal(a["references"],initial["references"]))
                        checks["same_noise_per_method"] &= bool(np.array_equal(a["noise"],b["noise"]))
                        checks["same_standard_normal_draws_across_sigma"] &= bool(np.allclose(a["noise"]/sigma,initial["noise"]/.005,rtol=1e-13,atol=1e-15))
                        checks["zero_initial_correction"] &= bool(np.max(abs(a["correction"][0]))==0)
                        checks["input_limits"] &= bool(np.max(abs(a["controls"]))<=.3+1e-12)
                        checks["all_completed"] &= g["rows"][j]["completed"]
                        checks["rollouts_checked"] += 1
                        gx=study.encode(a["states"][:-1])[1]
                        c=study.input_scale/gx*a["correction"]
                        crms,urms=float(np.sqrt(np.mean(c*c))),float(np.sqrt(np.mean(a["controls"]**2)))
                        correction_rms.append(crms); input_rms.append(urms); ratios.append(crms/urms)
                        physical_weights.append(float(a["weights"][1:,:study.n].mean()))
                        latent_weight_std.append(float(a["weights"][1:,study.n:].std(axis=0).mean()))
                magnitude.append({"sigma":sigma,"task":task,"method":method,
                    "preclipping_physical_correction_rms":float(np.mean(correction_rms)),
                    "actual_input_rms":float(np.mean(input_rms)),
                    "correction_to_input_rms_ratio":float(np.mean(ratios)),
                    "physical_weight_mean":float(np.mean(physical_weights)),
                    "latent_weight_temporal_std_mean":float(np.mean(latent_weight_std))})
    write_json(base/"noise_sweep"/"trajectory_checks.json",checks)
    write_json(base/"noise_sweep"/"compensation_magnitude.json",magnitude)
    assert all(checks[k] for k in checks if k not in ["rollouts_checked","all_completed"]),checks
    return checks


def check_covariance(base,study,sigmas):
    # Independent repeated innovations at the original held-out anchors. The
    # existing head is evaluated as-is; no fitting or controller selection.
    with np.load(base/"calibration_test.npz") as d:
        states,inputs,features=d["states"].copy(),d["inputs"].copy(),d["features"].copy()
    means=[]
    for x,u in zip(states,inputs):
        study.reset_simulation(); study.system.set(x); study.system.env.step(u)
        means.append(study.system.state())
    means=np.asarray(means)
    standard=np.random.default_rng(25112540).standard_normal((len(states),256,study.n))
    selected=json.loads((base/"controller_selection.json").read_text())["selected"]
    results=[]
    for sigma in sigmas:
        flat=(means[:,None,:]+sigma*study.system.scale*standard).reshape(-1,study.n)
        lifted=np.concatenate([study.encode(flat[i:i+4096])[0] for i in range(0,len(flat),4096)]).reshape(len(states),256,study.h)
        innovation=lifted-lifted.mean(axis=1,keepdims=True)
        actual=innovation.var(axis=1,ddof=1)
        row={"sigma":sigma,"anchors":len(states),"repeats":256,"seed":25112540,
             "head_sha256":sha(base/"innovation_head.pt"),
             "actual_latent_variance_mean":float(actual[:,study.n:].mean()),"methods":{}}
        for method in ["fixed","static","innovation"]:
            predicted=study.variance(method,features,sigma)
            weight=1/(1+selected.get(method,0)/study.d_ref*predicted)
            xi=-ETA*np.einsum("mh,arh->arm",study.Binv,innovation*weight[:,None,:])
            stats={"lifted_input_noise_energy":float(np.mean(np.sum(xi*xi,axis=-1)))}
            if method!="fixed":
                ratio=np.maximum(predicted[:,study.n:],1e-15)/np.maximum(actual[:,study.n:],1e-15)
                stats.update({"predicted_latent_variance_mean":float(predicted[:,study.n:].mean()),
                              "predicted_over_observed_mean":float(predicted[:,study.n:].mean()/actual[:,study.n:].mean()),
                              "log_variance_rmse":float(np.sqrt(np.mean(np.log(ratio)**2)))})
            row["methods"][method]=stats
        results.append(row)
        print(json.dumps({"covariance_check":row}),flush=True)
    write_json(base/"noise_sweep"/"variance_scaling_check.json",results)


def plot(base,groups,sigmas):
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9,"pdf.fonttype":42,
                         "axes.spines.top":False,"axes.spines.right":False})
    styles={"none":("#999999","s"),"fixed_eta001":("#41699b","o"),
            "static":("#bc9e55","^"),"innovation":("#318c83","D")}
    fig,axes=plt.subplots(2,3,figsize=(10,5.8),layout="constrained")
    for row,task in enumerate(["eight","star"]):
        for col,(metric,scale,title) in enumerate([("position_rmse_m",1000,"EE RMSE (mm)"),
                                                 ("cost",1,"Physical quadratic cost"),
                                                 ("saturation_fraction",100,"Saturated commands (%)")]):
            ax=axes[row,col]
            for method,(color,marker) in styles.items():
                mean=[groups[s,task,method][metric+"_mean"]*scale for s in sigmas]
                sd=[groups[s,task,method][metric+"_std"]*scale for s in sigmas]
                ax.errorbar(sigmas,mean,yerr=sd,label=LABELS[method],color=color,marker=marker,
                            markersize=4,lw=1,capsize=2,alpha=.9)
            ax.set_title(task.title()+": "+title)
            ax.set_xlabel("Normalized process-noise standard deviation")
            ax.set_xticks(sigmas,[f"{s:g}" for s in sigmas]); ax.grid(alpha=.2)
    handles,labels=axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc="outside lower center",ncol=4,frameon=False)
    fig.suptitle("Franka: fixed model, controller gains and covariance calibration; 10 paired trials per setting\nError bars: trial standard deviation",fontsize=10)
    for ext in ["png","pdf"]:
        fig.savefig(base/"noise_sweep"/f"noise_comparison.{ext}",dpi=200)
    plt.close(fig)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--base",required=True,type=Path)
    p.add_argument("--sigmas",type=float,nargs="+",default=[.005,.01,.02])
    p.add_argument("--variance-only",action="store_true")
    args=p.parse_args()
    if args.variance_only:
        study=Study(args.base); study.load_head()
        try:
            check_covariance(args.base,study,args.sigmas)
        finally:
            study.system.close()
        return
    groups=summarize(args.base,args.sigmas)
    study=Study(args.base); study.load_head()
    try:
        checks=inspect_trajectories(args.base,study,groups,args.sigmas)
        print(json.dumps({"trajectory_checks":checks}),flush=True)
        variance_file=args.base/"noise_sweep"/"variance_scaling_check.json"
        if variance_file.exists():
            cached=json.loads(variance_file.read_text())
            assert [r["sigma"] for r in cached]==args.sigmas
            assert all(r["head_sha256"]==sha(args.base/"innovation_head.pt") for r in cached)
        else:
            check_covariance(args.base,study,args.sigmas)
        integrity=verify_frozen(args.base)
        for task in ["eight","star"]:
            protocol=json.loads((args.base/"noise_sweep"/f"protocol_{task}.json").read_text())
            integrity[f"unchanged_head_{task}"]=sha(args.base/"innovation_head.pt")==protocol["head_sha256"]
        write_json(args.base/"noise_sweep"/"source_integrity.json",integrity)
        assert all(integrity.values()),integrity
    finally:
        study.system.close()
    plot(args.base,groups,args.sigmas)


if __name__=="__main__":
    main()
