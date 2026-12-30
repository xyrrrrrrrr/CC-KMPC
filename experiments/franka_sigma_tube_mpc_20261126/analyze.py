"""Read saved paired runs; report effects and verify experimental integrity."""
import json
from pathlib import Path
import numpy as np
from scipy.stats import norm
from validate import Study, BASE, OUT, Controller, prepare_models, N
from tube_mpc import save_json


def main():
    results = {"tasks": {}, "paired_checks": [], "window_checks": {}, "sensitivity": {}}
    keys = ["rmse_mm", "cost", "jitter_rms", "saturation_fraction", "solver_failures", "joint_violation_count",
            "preclip_input_violation_count", "median_control_ms", "p95_control_ms"]
    for task in ["eight", "star"]:
        folder = OUT/"test"/"sigma_0.005_r_100"/task
        summary = json.loads((folder/"summary.json").read_text())
        extra = json.loads((folder/"summary_baselines.json").read_text())
        summary["rows"].extend(extra["rows"])
        grouped = {m: [r for r in summary["rows"] if r["mode"] == m]
                   for m in ["lqr1", "lqr5", "lqr10", "nominal", "fixed", "state"]}
        results["tasks"][task] = {m: {k: {"mean": float(np.mean([r[k] for r in rows])),
                                                         "std": float(np.std([r[k] for r in rows]))}
                                                    for k in keys} for m, rows in grouped.items()}
        for seed in [26112621, 26112622, 26112623]:
            runs = {m: np.load(folder/f"{task}_{m}_{seed}.npz") for m in grouped}
            fixed, state = runs["fixed"], runs["state"]
            checks = {"task":task, "seed":seed,
                      "same_noise": all(np.array_equal(runs["lqr1"]["noise"], r["noise"]) for r in runs.values()),
                      "same_references": all(np.array_equal(runs["lqr1"]["references"], r["references"]) for r in runs.values()),
                      "same_initial_state": all(np.array_equal(runs["lqr1"]["states"][0], r["states"][0]) for r in runs.values()),
                      "max_state_vs_fixed_control_difference": float(np.max(abs(state["controls"] - fixed["controls"]))),
                      "max_state_vs_nominal_control_difference": float(np.max(abs(state["controls"] - runs["nominal"]["controls"]))),
                      "max_state_vs_fixed_joint_margin_difference": float(np.max(abs(state["state_margin"] - fixed["state_margin"]))),
                      "max_state_vs_fixed_input_margin_difference": float(np.max(abs(state["input_margin"] - fixed["input_margin"]))),
                      "state_covariance_latent_trace_cv": float(state["latent_trace"].std()/state["latent_trace"].mean()),
                      "fixed_future_input_margin_mean": float(fixed["input_margin"][:,:,1:].mean()),
                      "state_future_input_margin_mean": float(state["input_margin"][:,:,1:].mean())}
            assert checks["same_noise"] and checks["same_references"] and checks["same_initial_state"]
            results["paired_checks"].append(checks)
        for mode in ["fixed", "state"]:
            w = json.loads((OUT/"windows"/"sigma_0.005_r_100"/task/f"{task}_{mode}_windows.json").read_text())
            rows = w["rows"]; count = sum(r.get("windows",0) for r in rows)
            covered = sum(round(r["joint_window_tube_coverage"]*r["windows"]) for r in rows if "windows" in r)
            results["window_checks"][task+"_"+mode] = {"windows":count,
                "tube_covered":covered, "tube_coverage":covered/count,
                "constraint_coverage":sum(round(r["joint_window_constraint_coverage"]*r["windows"]) for r in rows if "windows" in r)/count}

    study = Study(BASE); study.load_head(); models = prepare_models(study)
    try:
        ctl = Controller(study,models,"state")
        qfractions, ufractions, latent_traces = [], [], []
        for task in ["eight","star"]:
            folder=OUT/"test"/"sigma_0.005_r_100"/task
            data=np.load(folder/f"{task}_state_26112621.npz")
            _,_,zr=study.reference(task,26112621)
            for k in [100,700,1600,2500]:
                z=study.encode(data["states"][k])[0]
                plan,status,d=ctl.plan(z,zr[k:k+N+1].T)
                assert plan is not None, status
                Sq=np.zeros((study.h,study.h)); Sf=Sq.copy()
                for i in range(N):
                    K=d["K"][i]
                    uq=np.diag(K@Sq@K.T); uf=np.diag(K@Sf@K.T)
                    if i>0: ufractions.extend((uf/np.maximum(uq+uf,1e-20)).tolist())
                    F=d["A"][i]+d["B"][i]@K
                    diag=d["Wdiag"][i]
                    Sq=F@Sq@F.T+np.diag(np.r_[diag[:study.n],np.zeros(study.h-study.n)])
                    Sf=F@Sf@F.T+np.diag(np.r_[np.zeros(study.n),diag[study.n:]])
                    qfractions.extend((np.diag(Sf)[:7]/np.maximum(np.diag(Sq+Sf)[:7],1e-20)).tolist())
                latent_traces.extend(d["Wdiag"][:,study.n:].sum(1).tolist())
        results["sensitivity"]={"learned_covariance_fraction_of_joint_position_prediction_variance":{
             "median":float(np.median(qfractions)),"max":float(np.max(qfractions))},
             "learned_covariance_fraction_of_future_input_variance":{
             "median":float(np.median(ufractions)),"max":float(np.max(ufractions))}}
        cal=np.load(OUT/"calibration_train.npz")
        pred=study.variance("innovation",cal["next_features"],.005)
        results["fixed_mean_check_max_error"]=float(np.max(abs(pred.mean(0)/.005**2-models["fixed_unit_cov"])))
    finally: study.system.close()
    save_json(OUT/"analysis.json",results)
    print(json.dumps(results,indent=2))


if __name__=="__main__":main()
