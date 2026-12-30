"""Diagnose gain, input direction and predictable residual content on Franka."""
import argparse
import json
import os
from pathlib import Path
import sys

for name in ["OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"]:
    os.environ.setdefault(name,"1")
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/"experiments/franka_sigma_feasibility_20261125"))
from feasibility import Study, write_json, sha, CHECKPOINT
from noise_sweep import sigma_tag, verify_frozen

BASE=ROOT/"results/franka_sigma_feasibility_20261125"
OUT=ROOT/"results/franka_residual_audit_20261125"


def energy(x):
    return float(np.mean(np.sum(x*x,axis=-1)))


def ridge_fit(x,y):
    center=x.mean(axis=0); scale=np.maximum(x.std(axis=0),1e-6)
    center_y=y.mean(axis=0); xs=(x-center)/scale
    coef=np.linalg.solve(xs.T@xs+len(x)*1e-3*np.eye(x.shape[1]),xs.T@(y-center_y))
    return {"center":center,"scale":scale,"center_y":center_y,"coef":coef}


def ridge_predict(model,x):
    return (x-model["center"])/model["scale"]@model["coef"]+model["center_y"]


def offline(study):
    results=[]
    for sigma in [.005,.02]:
        parent=BASE if sigma==.005 else BASE/"noise_sweep"/sigma_tag(sigma)
        for task in ["eight","star"]:
            samples=[]
            for trial in range(10):
                with np.load(parent/"test/none"/task/f"trial_{trial:03d}.npz") as f:
                    x=f["states"].copy(); u=f["controls"].copy(); v=f["noise"].copy()
                    residual=f["residual"].copy()
                z,gx=study.encode(x[:-1]); zn=study.encode(x[1:])[0]
                clean=study.encode(x[1:]-v)[0]
                noise=zn-clean; bias=residual-noise
                projected=residual@study.Binv.T
                filtered=np.zeros_like(projected)
                for k in range(1,len(projected)):
                    filtered[k]=.95*filtered[k-1]+.05*projected[k-1]
                xi=u/study.input_scale*gx
                samples.append({"residual":residual,"bias":bias,"noise":noise,
                    "projected":projected,"filtered":filtered,
                    "zu":np.c_[z,xi],"zup":np.c_[z[1:],xi[1:],projected[:-1]],
                    "states":x,"controls":u})
            domains={"full_lift":np.eye(study.h),"joint_position":np.eye(study.h)[:7],
                     "joint_velocity":np.eye(study.h)[7:14],"learned_coordinates":np.eye(study.h)[14:],
                     "input_projection":study.Binv}
            decomposition={}
            for name,projection in domains.items():
                r=np.concatenate([s["residual"]@projection.T for s in samples])
                b=np.concatenate([s["bias"]@projection.T for s in samples])
                n=np.concatenate([s["noise"]@projection.T for s in samples])
                previous=np.concatenate([s["residual"][:-1]@projection.T for s in samples])
                current=np.concatenate([s["residual"][1:]@projection.T for s in samples])
                decomposition[name]={"residual_energy":energy(r),"noisefree_model_error_energy":energy(b),
                    "process_lift_increment_energy":energy(n),"cross_energy":float(2*np.mean(np.sum(b*n,axis=1))),
                    "constant_mean_energy_fraction":float(np.sum(r.mean(axis=0)**2)/energy(r)),
                    "lag1_uncentered_cosine":float(np.mean(np.sum(previous*current,axis=1))/np.sqrt(energy(previous)*energy(current))),
                    "persistence_skill_vs_zero":1-energy(current-previous)/energy(current)}
            train,test=samples[:5],samples[5:]
            target_train=np.concatenate([s["projected"][1:] for s in train])
            target_test=np.concatenate([s["projected"][1:] for s in test])
            prev_train=np.concatenate([s["projected"][:-1] for s in train])
            prev_test=np.concatenate([s["projected"][:-1] for s in test])
            scalar=float(np.sum(prev_train*target_train)/np.sum(prev_train**2))
            predictions={"zero":np.zeros_like(target_test),
                         "constant_mean":np.broadcast_to(target_train.mean(axis=0),target_test.shape),
                         "previous_residual":prev_test,"fitted_scalar_previous":scalar*prev_test,
                         "ema_005":np.concatenate([s["filtered"][1:] for s in test])}
            model_folder=OUT/"predictors"/sigma_tag(sigma)/task
            model_folder.mkdir(parents=True,exist_ok=True)
            for name,xtr,xte in [
                ("affine_previous",prev_train,prev_test),
                ("current_state_input",np.concatenate([s["zu"][1:] for s in train]),np.concatenate([s["zu"][1:] for s in test])),
                ("current_state_input_previous",np.concatenate([s["zup"] for s in train]),np.concatenate([s["zup"] for s in test]))]:
                model=ridge_fit(xtr,target_train); predictions[name]=ridge_predict(model,xte)
                np.savez(model_folder/f"{name}.npz",**model)
            prediction_metrics={}
            for name,pred in predictions.items():
                prediction_metrics[name]={"mse":energy(target_test-pred),
                    "skill_vs_zero":1-energy(target_test-pred)/energy(target_test),
                    "skill_vs_train_constant":1-energy(target_test-pred)/energy(target_test-target_train.mean(axis=0)),
                    "prediction_energy_over_target":energy(pred)/energy(target_test)}
            row={"sigma":sigma,"task":task,"train_seeds":list(range(10001,10006)),
                 "heldout_seeds":list(range(10006,10011)),"decomposition":decomposition,
                 "fitted_scalar_previous":scalar,"prediction":prediction_metrics}
            results.append(row)
            write_json(OUT/"offline.json",results)
            print(json.dumps(row),flush=True)
    blocks={}
    for name,sl in [("joint_position",slice(0,7)),("joint_velocity",slice(7,14)),("learned",slice(14,None))]:
        blocks[name]={"B_frobenius_squared":float(np.sum(study.B[sl]**2)),
                      "Bdagger_frobenius_squared":float(np.sum(study.Binv[:,sl]**2))}
    write_json(OUT/"matrix_geometry.json",{"blocks":blocks,"B_singular_values":np.linalg.svd(study.B,compute_uv=False).tolist(),
        "position_B_singular_values":np.linalg.svd(study.B[:7],compute_uv=False).tolist(),
        "Bdagger_B_max_error":float(np.max(abs(study.Binv@study.B-np.eye(study.m))))})


def main():
    p=argparse.ArgumentParser(); p.add_argument("stage",choices=["offline"])
    args=p.parse_args(); OUT.mkdir(parents=True,exist_ok=True)
    verify_frozen(BASE)
    study=Study(BASE)
    try:
        offline(study)
        write_json(OUT/"integrity.json",verify_frozen(BASE))
    finally:
        study.system.close()


if __name__=="__main__":
    main()
