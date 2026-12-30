"""Increase process noise with the previously selected controller unchanged."""
import argparse
import json
from pathlib import Path

import numpy as np

from feasibility import Study, METHODS, ROOT, CHECKPOINT, SEEDS, HORIZON, sha, write_json


def sigma_tag(sigma):
    return "sigma_" + f"{sigma:.4f}".rstrip("0").replace(".", "p")


def verify_frozen(base):
    protocol = json.loads((base/"protocol.json").read_text())
    checks = {f:sha(ROOT/f)==v for f,v in protocol["source_sha256"].items()}
    checks["checkpoint"] = sha(CHECKPOINT)==protocol["checkpoint_sha256"]
    checks["rollout_script"] = sha(Path(__file__).with_name("feasibility.py"))==protocol["script_sha256"]
    assert all(checks.values()), checks
    return checks


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base", required=True, type=Path)
    p.add_argument("--task", choices=["eight", "star"], required=True)
    p.add_argument("--sigmas", type=float, nargs="+", default=[.01, .02])
    p.add_argument("--trials", type=int, default=10)
    args = p.parse_args()
    assert all(s > .005 for s in args.sigmas)
    out = args.base/"noise_sweep"
    out.mkdir(parents=True, exist_ok=True)
    integrity = verify_frozen(args.base)
    study = Study(args.base)
    study.load_head()
    selected = json.loads((args.base/"controller_selection.json").read_text())["selected"]
    protocol = {"task":args.task, "sigmas":args.sigmas, "trials":args.trials,
                "seed":SEEDS["control_test"], "horizon":HORIZON,
                "selected_alpha":selected, "fixed_d_ref":study.d_ref,
                "lambda_fixed":{m:a/study.d_ref for m,a in selected.items()},
                "noise_scaling":"Variance predictions use sigma squared; lambda, head and gains stay fixed",
                "paired_noise":"Same standard-normal draws across methods and noise levels",
                "head_sha256":sha(args.base/"innovation_head.pt"),
                "script_sha256":sha(__file__), "source_integrity":integrity}
    write_json(out/f"protocol_{args.task}.json", protocol)
    try:
        for sigma in args.sigmas:
            for name,(method,eta) in METHODS.items():
                folder = out/sigma_tag(sigma)/"test"/name/args.task
                folder.mkdir(parents=True, exist_ok=True)
                metrics = folder/"metrics.json"
                if metrics.exists():
                    old = json.loads(metrics.read_text())
                    assert old["sigma"]==sigma and old["trials"]==args.trials
                    print("EXISTS", metrics, flush=True)
                    continue
                alpha = selected.get(method, 0.)
                rows = []
                for j in range(args.trials):
                    row = study.rollout(method, args.task, SEEDS["control_test"]+j,
                            eta, alpha, save=folder/f"trial_{j:03d}.npz", sigma=sigma)
                    rows.append(row)
                    print(json.dumps({"sigma":sigma,"task":args.task,"method":name,
                        "trial":j+1,"trials":args.trials,"completed":row["completed"],
                        "rmse_mm":1000*row["position_rmse_m"],"cost":row["cost"]}),flush=True)
                result = {"method_name":name,"method":method,"task":args.task,"sigma":sigma,
                          "eta":eta,"alpha":alpha,"lambda":alpha/study.d_ref,
                          "trials":args.trials,"seed":SEEDS["control_test"],"horizon":HORIZON,
                          "rows":rows,"completion_percent":100*float(np.mean([r["completed"] for r in rows]))}
                for key in ["cost", "position_rmse_m", "position_p95_m", "position_max_m",
                            "joint_rmse_rad", "input_jitter_rms", "input_energy",
                            "saturation_fraction", "correction_rms", "median_controller_ms"]:
                    result[key+"_mean"] = float(np.mean([r[key] for r in rows]))
                    result[key+"_std"] = float(np.std([r[key] for r in rows]))
                write_json(metrics,result)
        write_json(out/f"source_integrity_{args.task}.json", verify_frozen(args.base))
    finally:
        study.system.close()


if __name__ == "__main__":
    main()
