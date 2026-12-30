"""User-authorized 50-seed experiment after the Phase 2.6 health gate passes."""

import os
for key in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"):os.environ[key]="1"
from concurrent.futures import ProcessPoolExecutor,as_completed
from datetime import datetime,timezone
import copy
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from threadpoolctl import threadpool_limits
import yaml
from envs import ScalarPlant,make_dataset
from training import train_task,load_mean,load_head,write_json
from models import NumpyModel,NumpyCovariance
import run_phase2 as scalar
import phase2_6_panda as panda

ROOT=Path(__file__).resolve().parent
OUT=ROOT/"results/phase3"
SCALAR=OUT/"scalar"


def scalar_settings():
    cfg=yaml.safe_load((ROOT/"configs/phase3_scalar_locked.yaml").read_text())
    cfg["prototype"]["epochs"]=cfg["training"]["epochs"]
    cfg["evaluation"]["prototype_mc_seeds"]=list(range(2001,2051))
    cfg["phase3"]["status"]="authorized_after_phase2_6_health"
    cfg["phase3"]["authorization"]="user conditional authorization after Phase2.6 health pass"
    return cfg


def prepare_scalar(cfg):
    (SCALAR/"data").mkdir(parents=True,exist_ok=True)
    (SCALAR/"config.yaml").write_text(yaml.safe_dump(cfg,sort_keys=False))
    for system in ("duffing","pendulum"):
        plant=ScalarPlant(system,cfg["systems"][system])
        for split,count in plant.config["trajectories"].items():
            path=SCALAR/"data"/(system+"_"+split+".npz")
            if path.exists():continue
            data=make_dataset(plant,count,plant.config["trajectory_steps"],plant.config["train_sigma"],
                              cfg["training"]["split_seeds"][split]+3000)
            np.savez_compressed(path,**data)
            print("PHASE3_DATA",system,split,int(data["valid"].sum()),int(data["terminated_episodes"]),flush=True)


def train_scalar(cfg):
    tasks=[(str(SCALAR),system,mode,seed,cfg) for system in ("duffing","pendulum")
           for mode in ("bilinear","control-lifted") for seed in cfg["training"]["model_seeds"]]
    tasks += [(str(SCALAR),"pendulum","linear",seed,cfg) for seed in cfg["prototype"]["training_seeds"]]
    with ProcessPoolExecutor(max_workers=2) as pool:
        futures=[pool.submit(train_task,*task) for task in tasks]
        for future in as_completed(futures):future.result()


def scalar_tuning(cfg):
    scalar.OUTPUT=SCALAR
    plant=ScalarPlant("pendulum",cfg["systems"]["pendulum"])
    folder=SCALAR/"models/pendulum/control-lifted/11"
    mean=load_mean(folder/"mean.pt");head=NumpyCovariance(load_head(folder,mean,"JacBlock",cfg))
    linear=NumpyModel(load_mean(SCALAR/"models/pendulum/linear/11/mean.pt"))
    ref=plant.reference(500+plant.config["horizon"]+1)
    choices={"pendulum":{}};records=[]
    for method,param,values in (("Tube-KMPC","tube_quantile",(.95,.975,.99,.995)),("ESO-KMPC","eso_gain",(.05,.1,.2,.4))):
        rows=[]
        for value in values:
            controller=scalar.make_controller(method,linear,head,plant,cfg,baseline_options={param:value})
            metrics=[scalar.simulate(controller,plant,seed,.01,500,ref)[0] for seed in range(3001,3011)]
            row=dict(method=method,parameter=param,value=value,rmse=float(np.mean([r["rmse"] for r in metrics])),
                     violation_pct=float(np.mean([r["violation_pct"] for r in metrics])),failures=sum(r["failed"] for r in metrics))
            rows.append(row);records.append(row);write_json(SCALAR/"baseline_tuning_candidates.json",records)
        acceptable=[r for r in rows if not r["failures"] and r["violation_pct"]<=5]
        best=min(acceptable,key=lambda r:r["rmse"]) if acceptable else min(rows,key=lambda r:(r["failures"],r["violation_pct"],r["rmse"]))
        choices["pendulum"][param]=best["value"]
    write_json(SCALAR/"baseline_tuning.json",choices)


def scalar_case(mode,multiplier,cfg):
    torch.set_num_threads(1);scalar.OUTPUT=SCALAR
    with threadpool_limits(limits=1):
        plant=ScalarPlant("pendulum",cfg["systems"]["pendulum"])
        folder=SCALAR/"models/pendulum"/mode/"11";mean=load_mean(folder/"mean.pt")
        model=NumpyModel(mean);head=NumpyCovariance(load_head(folder,mean,"JacBlock",cfg))
        linear=NumpyModel(load_mean(SCALAR/"models/pendulum/linear/11/mean.pt"))
        steps=plant.config["evaluation_steps"];ref=plant.reference(steps+plant.config["horizon"]+1)
        path=SCALAR/"cases"/("%s_%gx.json"%(mode,multiplier))
        rows=json.loads(path.read_text()) if path.exists() else []
        for method in panda.METHODS:
            chosen=linear if method in ("DKUC","Tube-KMPC","ESO-KMPC") else model
            controller=scalar.make_controller(method,chosen,head,plant,cfg)
            done={r["seed"] for r in rows if r["method"]==method}
            for seed in range(2001,2051):
                if seed in done:continue
                row,arrays=scalar.simulate(controller,plant,seed,.01*multiplier,steps,ref)
                row.update(system="pendulum",mode=mode,noise_multiplier=multiplier,method=method)
                rows.append(row);write_json(path,rows)
                trace=SCALAR/"traces"/mode/("%s_%gx_%d.npz"%(method,multiplier,seed));trace.parent.mkdir(parents=True,exist_ok=True)
                np.savez_compressed(trace,**arrays)
            print("PHASE3_PENDULUM",mode,multiplier,method,len(rows),flush=True)
        return rows


def panda_case(mode,task,multiplier,cfg):
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        bounds=cfg["selected_tasks"][task];plant=panda.TaskPanda(cfg["systems"]["franka"],bounds)
        model,head=panda.trained(mode,cfg);linear,_=panda.trained("linear",cfg)
        options=json.loads((panda.OUT/"baseline_tuning.json").read_text())[task]
        ref=plant.reference(task,1006)[0]
        path=OUT/"panda/cases"/("%s_%s_%gx.json"%(mode,task,multiplier))
        rows=json.loads(path.read_text()) if path.exists() else []
        try:
            for method in panda.METHODS:
                chosen=linear if method in ("DKUC","Tube-KMPC","ESO-KMPC") else model
                controller=panda.controller_factory(method,chosen,head,plant,cfg,options)
                done={r["seed"] for r in rows if r["method"]==method}
                for seed in range(2101,2151):
                    if seed in done:continue
                    row,arrays=panda.simulate(controller,plant,ref,seed,bounds["sigma"]*multiplier,1000)
                    row.update(system="franka",mode=mode,task=task,method=method,noise_multiplier=multiplier)
                    rows.append(row);write_json(path,rows)
                    trace=OUT/"panda/traces"/mode/task/("%s_%gx_%d.npz"%(method,multiplier,seed));trace.parent.mkdir(parents=True,exist_ok=True)
                    arrays["shift_diagonal"]=np.diagonal(arrays.pop("shift"),axis1=-2,axis2=-1).copy()
                    arrays.pop("noise")
                    arrays["noise_seed"]=np.array(seed);arrays["noise_sigma"]=np.array(bounds["sigma"]*multiplier)
                    np.savez_compressed(trace,**arrays)
                print("PHASE3_PANDA",mode,task,multiplier,method,len(rows),flush=True)
        finally:plant.close()
        return rows


def representation(cfg):
    scalar.OUTPUT=SCALAR;rows=[]
    from diagnostics import dare_audit
    for system in ("duffing","pendulum"):
        for mode in ("control-lifted","bilinear"):
            rows.extend(scalar.representation_metrics(system,mode,cfg))
            write_json(SCALAR/"representation.json",rows)
            dare_audit(SCALAR,system,mode,cfg)


def sensitivities(cfg):
    scalar.OUTPUT=SCALAR
    from diagnostics import sensitivity
    for mode in ("control-lifted","bilinear"):
        sensitivity(SCALAR,"pendulum",mode,cfg,scalar.simulate,scalar.make_controller)


def timings(cfg):
    scalar.OUTPUT=SCALAR
    torch.set_num_threads(1)
    if torch.get_num_interop_threads()!=1:torch.set_num_interop_threads(1)
    from phase2_5_benchmark import core_load
    import time
    allowed=sorted(os.sched_getaffinity(0));freq={}
    for cpu in allowed:
        path=Path("/sys/devices/system/cpu/cpu%d/cpufreq/cpuinfo_max_freq"%cpu)
        freq[cpu]=int(path.read_text()) if path.exists() else 0
    cores=[c for c in allowed if freq[c]==max(freq.values())]
    first=core_load();time.sleep(.25);last=core_load()
    cpu=min(cores,key=lambda c:1-(last[c][1]-first[c][1])/max(last[c][0]-first[c][0],1))
    os.sched_setaffinity(0,{cpu});rows=[]
    with threadpool_limits(limits=1):
        for mode in ("control-lifted","bilinear"):
            for method in panda.METHODS:
                row=scalar.timing_benchmark("pendulum",mode,cfg,method)
                row["cpu_affinity"]=[cpu];rows.append(row);write_json(SCALAR/"timing.json",rows)


def main():
    health=json.loads((panda.OUT/"health_gate.json").read_text())
    assert health["passed"],"Phase2.6 health conditions have not passed"
    OUT.mkdir(parents=True,exist_ok=True)
    scalar_cfg=scalar_settings();panda_cfg=yaml.safe_load((panda.OUT/"config.locked.yaml").read_text())
    (OUT/"panda_config.yaml").write_text(yaml.safe_dump(panda_cfg,sort_keys=False))
    frozen={str(path.relative_to(ROOT)):hashlib.sha256(path.read_bytes()).hexdigest()
            for path in (panda.OUT/"models").rglob("*.pt")}
    write_json(OUT/"provenance.json",dict(source_sha256=hashlib.sha256((ROOT/"inputs/source.tex").read_bytes()).hexdigest(),
        frozen_panda_checkpoints=frozen,panda_config_sha256=hashlib.sha256((panda.OUT/"config.locked.yaml").read_bytes()).hexdigest(),
        execution_code_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in ROOT.glob("*.py")},
        expected_control_episodes=dict(pendulum=2800,franka=5600),
        noise_protocol="bounded_noise fixed implementation; paired realization across methods per system/task/multiplier/seed",
        storage="compressed raw states/controls and diagonal OOD summaries; Panda noise reproducible from saved seed/sigma; no epoch checkpoints"))
    progress=dict(phase=3,status="running",started_utc=datetime.now(timezone.utc).isoformat(),
        authorized_by="user conditional authorization after Phase2.6 health pass",seeds_per_condition=50,
        duffing_scope="Q1 only",pendulum_interior_metrics="standard<.9; deep<.7 across H planned steps; all50 seeds",stages=[])
    write_json(OUT/"progress.json",progress)
    def stage(name,fn):
        row=dict(stage=name,started_utc=datetime.now(timezone.utc).isoformat());progress["stages"].append(row);write_json(OUT/"progress.json",progress)
        fn();row.update(completed_utc=datetime.now(timezone.utc).isoformat(),returncode=0);write_json(OUT/"progress.json",progress)
    stage("full_scalar_data",lambda:prepare_scalar(scalar_cfg))
    stage("full_scalar_training",lambda:train_scalar(scalar_cfg))
    stage("validation_baselines",lambda:scalar_tuning(scalar_cfg))
    stage("Q1_representation",lambda:representation(scalar_cfg))
    def controls():
        with ProcessPoolExecutor(max_workers=4) as pool:
            jobs=[pool.submit(scalar_case,mode,m,scalar_cfg) for mode in ("control-lifted","bilinear") for m in (1,1.5,2,3)]
            jobs += [pool.submit(panda_case,mode,task,m,panda_cfg) for mode in ("control-lifted","bilinear") for task in ("eight","star") for m in (1,1.5,2,3)]
            for result in as_completed(jobs):result.result()
    stage("50_seed_controls",controls)
    stage("50_seed_pendulum_sensitivity",lambda:sensitivities(scalar_cfg))
    stage("isolated_final_scalar_timing",lambda:timings(scalar_cfg))
    assert all(hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==digest for name,digest in frozen.items()),"Panda checkpoint changed during formal run"
    progress.update(status="complete",completed_utc=datetime.now(timezone.utc).isoformat())
    write_json(OUT/"progress.json",progress)
    import phase4_export
    phase4_export.main()


if __name__=="__main__":
    try:
        main()
    except BaseException as error:
        path=OUT/"progress.json"
        if path.exists():
            progress=json.loads(path.read_text())
            progress.update(status="failed",failure=type(error).__name__+": "+str(error),
                            failed_utc=datetime.now(timezone.utc).isoformat())
            write_json(path,progress)
        raise
