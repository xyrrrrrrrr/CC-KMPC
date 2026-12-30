"""Phase 2.6: common task torque limits, wide corridors and realtime QPs."""

import os
for variable in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"):
    os.environ[variable]="1"
import argparse
import copy
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
from time import perf_counter
import numpy as np
import torch
from threadpoolctl import threadpool_limits
import yaml
from envs import PandaPlant,bounded_noise
from phase2_5_panda import PandaCoordinates,METHODS,aggregate,metric_mean
from controllers import KMPC,OneStepFilter,terminal_pair
from models import NumpyModel,NumpyCovariance
from training import train_mean,train_head,load_mean,load_head,write_json
from panda_realtime_qp import RealtimeQP,prepare_realtime

ROOT=Path(__file__).resolve().parent
OUT=ROOT/"results/phase2_6_panda"
REPORT=ROOT/"reports/phase2_6"


class TaskPanda(PandaCoordinates):
    def __init__(self,config,bounds=None):
        super().__init__(config,bounds)
        self.reference_amplitude=config["reference_amplitude"]
        self.reference_frequency=config["reference_frequency_factor"]

    def reference(self,task,steps,amplitude=None,frequency=None):
        return super().reference(task,steps,
            self.reference_amplitude if amplitude is None else amplitude,
            self.reference_frequency if frequency is None else frequency)


def configure():
    OUT.mkdir(parents=True,exist_ok=True)
    config=yaml.safe_load((ROOT/"configs/phase2_6_panda.yaml").read_text())
    cfg=config["systems"]["franka"];design=config["panda_recheck"]
    cfg.update(reference_amplitude=design["amplitude"],reference_frequency_factor=design["frequency_factor"])
    plant=TaskPanda(cfg)
    geometry={};peaks=np.zeros(7)
    try:
        for task in ("eight","star"):
            reference,ddq,_=plant.reference(task,1006)
            torque=[]
            for x,a in zip(reference+plant.offset,ddq):
                M,c=plant.physics.mass_coriolis(x);torque.append(M@a+c)
            torque=np.asarray(torque)
            peak=np.max(np.abs(torque),axis=0);peaks=np.maximum(peaks,peak)
            geometry[task]=dict(reference_q_min=reference[:,:7].min(0).tolist(),
                reference_q_max=reference[:,:7].max(0).tolist(),
                reference_velocity_max=np.max(np.abs(reference[:,7:]),axis=0).tolist(),
                reference_torque_peak=peak.tolist())
    finally:plant.close()
    hardware=np.asarray(cfg["input_limits"])
    software=np.maximum(peaks/design["reference_torque_target_fraction"],
                         np.asarray(cfg["torque_scale"])*design["torque_floor_acceleration_units"])
    cfg["hardware_torque_limits"]=hardware.tolist()
    cfg["input_limits"]=np.minimum(software,hardware).tolist()
    cfg["domain_low"]=design["physical_domain_low"]
    cfg["domain_high"]=design["physical_domain_high"]
    config["task_geometry"]=geometry
    (OUT/"config.training.yaml").write_text(yaml.safe_dump(config,sort_keys=False))
    write_json(OUT/"torque_bounds.json",dict(hardware=hardware.tolist(),software=cfg["input_limits"],
        units=cfg["torque_scale"],reference_peaks=peaks.tolist(),
        maximum_reference_ratio=(peaks/np.asarray(cfg["input_limits"])).tolist(),
        R_physical=cfg["r_diagonal"],R_normalized=(np.asarray(cfg["r_diagonal"])*np.asarray(cfg["torque_scale"])**2).tolist(),
        model_requires_recollection=True,all_methods_same_limits=True))
    print("TASK_TORQUE_LIMITS",cfg["input_limits"],flush=True)


def collect(split,count,config):
    path=OUT/"data"/(split+".npz")
    if path.exists():return json.loads(path.with_suffix(".json").read_text())
    cfg=config["systems"]["franka"];design=config["panda_recheck"]
    plant=TaskPanda(cfg);rng=np.random.default_rng(config["training"]["split_seeds"][split])
    steps=cfg["trajectory_steps"]
    states=np.zeros((count,steps+1,14));controls=np.zeros((count,steps,7));physical=np.zeros_like(controls)
    valid=np.zeros((count,steps),dtype=bool);cache={};metadata=[]
    sigmas=[];start=perf_counter()
    try:
        for ep in range(count):
            task=("eight","star","boundary","eight","star")[ep%5]
            amplitude=design["training_amplitudes"][ep%3]
            frequency=design["training_frequency_factors"][(ep//3)%3]
            key=(task,amplitude,frequency)
            cycle=round(1/(.08*frequency*plant.dt))
            if key not in cache:cache[key]=plant.reference(task,cycle+steps+2,amplitude,frequency)[:2]
            shift=int(rng.integers(cycle));refs,acc=[v[shift:shift+steps+1] for v in cache[key]]
            x=refs[0]+np.r_[rng.uniform(-.025,.025,7),rng.uniform(-.08,.08,7)]
            states[ep,0]=x
            sigma=cfg["train_sigma"]*design["training_noise_multipliers"][ep%4]
            sigmas.append(sigma);noise=bounded_noise(rng,(steps,14),sigma)
            phase=rng.uniform(-np.pi,np.pi,7)
            exited=False
            for k in range(steps):
                mass,c=plant.physics.mass_coriolis(x+plant.offset)
                correction=acc[k]+36*(refs[k,:7]-x[:7])+12*(refs[k,7:]-x[7:])
                wave=np.sin(2*np.pi*.7*k*plant.dt+phase)+.5*np.sin(2*np.pi*1.3*k*plant.dt+phase)
                exploration=.15*np.asarray(cfg["input_limits"])*(wave/1.5+.15*rng.standard_normal(7))
                torque=np.clip(mass@correction+c+exploration,
                               -np.asarray(cfg["input_limits"]),cfg["input_limits"])
                u=torque/plant.scale
                following=plant.step(x,u,noise[k])
                states[ep,k+1],controls[ep,k],physical[ep,k]=following,u,torque
                valid[ep,k]=True;x=following
                if not np.isfinite(x).all() or np.any(x<cfg["domain_low"]) or np.any(x>cfg["domain_high"]):
                    exited=True;break
            metadata.append(dict(task=task,amplitude=amplitude,frequency=frequency,sigma=sigma,
                                 completed_steps=k+1,domain_exit=exited))
            if (ep+1)%50==0:print("DATA26",split,ep+1,count,round(perf_counter()-start,1),flush=True)
    finally:plant.close()
    path.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(path,states=states,controls=controls,physical_torque=physical,valid=valid,
                         episode_sigma=np.asarray(sigmas))
    visited=states[:,:-1][valid];actions=physical[valid]
    info=dict(split=split,trajectories=count,valid_transitions=int(valid.sum()),
        terminated_episodes=sum(r["domain_exit"] for r in metadata),
        state_min=visited.min(0).tolist(),state_max=visited.max(0).tolist(),
        physical_torque_min=actions.min(0).tolist(),physical_torque_max=actions.max(0).tolist(),
        saturation_fraction=np.mean(np.abs(actions)>=.999*np.asarray(cfg["input_limits"]),axis=0).tolist(),
        trajectories_metadata=metadata,seconds=perf_counter()-start)
    write_json(path.with_suffix(".json"),info)
    return info


def dataset():
    result={}
    for s in ("train","validation","test"):
        with np.load(OUT/"data"/(s+".npz")) as a:result[s]=dict(a)
    return result


def train(mode,config):
    torch.set_num_threads(4)
    if torch.get_num_interop_threads()!=1:torch.set_num_interop_threads(1)
    data=dataset();folder=OUT/"models"/mode/"11"
    cfg=copy.deepcopy(config)
    if mode=="bilinear":cfg["training"]["learning_rates"][0]=1e-4
    model=train_mean(folder,14,7,46,mode,11,data["train"],data["validation"],cfg)
    if mode!="linear":
        nominal={}
        for split in ("train","validation"):
            keep=np.isclose(data[split]["episode_sigma"],cfg["systems"]["franka"]["train_sigma"])
            nominal[split]={k:(v[keep] if v.ndim and v.shape[0]==len(keep) else v)
                            for k,v in data[split].items()}
        torch.manual_seed(11);train_head(folder,model,nominal["train"],nominal["validation"],cfg,"JacBlock")
        write_json(folder/"covariance_data_policy.json",dict(stage1="all declared noise levels for state/input domain coverage",
             stage2="nominal sigma episodes only; no OOD variance mixed into nominal head",
             train_episodes=len(nominal["train"]["valid"]),validation_episodes=len(nominal["validation"]["valid"])))
    (folder/"config.yaml").write_text(yaml.safe_dump(cfg,sort_keys=False))
    print("TRAIN26_DONE",mode,flush=True)


def trained(mode,config):
    folder=OUT/"models"/mode/"11";mean=load_mean(folder/"mean.pt")
    head=None if mode=="linear" else NumpyCovariance(load_head(folder,mean,"JacBlock",config))
    return NumpyModel(mean),head


def tube_margin(model,plant,quantile):
    with np.load(OUT/"data/validation.npz") as a:
        nominal=np.isclose(a["episode_sigma"],plant.config["train_sigma"])
        mask=a["valid"]&nominal[:,None]
        x=a["states"][:,:-1][mask];u=a["controls"][mask];y=a["states"][:,1:][mask]
    residual=y-model.predict(model.lift(x),u)[:,:14]
    bound=np.quantile(np.abs(residual),quantile,axis=0)
    pair=terminal_pair(model,np.diag(plant.config["q_diagonal"]),np.diag(plant.config["r_diagonal"]))
    acl=pair["Ax"]+pair["Bx"]@pair["Kx"]
    radius=np.zeros(14);power=np.eye(14)
    for _ in range(300):radius+=np.abs(power)@bound;power=acl@power
    return np.abs(plant.Gamma)@radius


def controller_factory(method,model,head,plant,config,options=None):
    settings=config["controller"];options=options or {}
    if method=="Det-KMPC+Filter":
        nominal=prepare_realtime(KMPC(model,head,plant,settings,deterministic=True),settings)
        filtered=OneStepFilter(nominal,head,settings["risk_per_face"])
        # The safety-filter objective is a normalized minimal intervention,
        # separate from the common physical Q/R of the nominal MPC.
        filtered.filter_r_diagonal=1/plant.limit**2
        D=plant.limit.copy()
        D*=settings.get("input_unit_factor",1.0)
        filtered.qp=RealtimeQP(7,len(plant.gamma),settings,D,hard=True)
        filtered.restoration=RealtimeQP(7,len(plant.gamma),settings,D)
        return filtered
    fixed=tube_margin(model,plant,options.get("tube_quantile",.99)) if method=="Tube-KMPC" else None
    controller=KMPC(model,head,plant,settings,deterministic=method in ("Det-KMPC","DKUC","ESO-KMPC","Tube-KMPC"),
        ood=method=="CC-KMPC",eso=method=="ESO-KMPC",eso_gain=options.get("eso_gain",.2),fixed_margin=fixed)
    return prepare_realtime(controller,settings)


def simulate(controller,plant,reference,seed,sigma,steps,record_qp=False):
    controller.reset();noise=bounded_noise(np.random.default_rng(seed),(steps,14),sigma)
    states=[reference[0].copy()];actions=[];timing=[];qp_times=[];shifts=[]
    counters=dict(iteration_limit_steps=0,numerical_restoration_steps=0,hard_filter_fallback_steps=0,
                  midpoint_guard_steps=0,midpoint_guard_pairs=0,corridor_crossing_pairs=0)
    failure=None
    for k in range(steps):
        try:
            u=controller.compute(states[-1],reference[k:k+controller.H+1])
            following=plant.step(states[-1],u,noise[k])
            if not np.isfinite(following).all() or np.max(np.abs(following))>100:
                raise FloatingPointError("physical state diverged")
        except Exception as error:
            failure="%s: %s"%(type(error).__name__,error);break
        states.append(following);actions.append(u)
        info=controller.info;timing.append(info["total_ms"]);qp_times.append(info["qp_ms"]);shifts.append(info["shift"])
        counters["iteration_limit_steps"]+=int(info.get("iteration_limit_warning",False))
        counters["numerical_restoration_steps"]+=int(info.get("numerical_restoration",False))
        counters["hard_filter_fallback_steps"]+=int(info.get("hard_filter_infeasible",False))
        counters["midpoint_guard_steps"]+=int(info.get("midpoint_guard_pairs",0)>0)
        counters["midpoint_guard_pairs"]+=info.get("midpoint_guard_pairs",0)
        counters["corridor_crossing_pairs"]+=info.get("corridor_crossing_pairs",0)
        if np.any(following<plant.config["domain_low"]) or np.any(following>plant.config["domain_high"]):
            failure="OperatingDomainExit: first compact operating-domain exit";break
    count=len(actions);x=np.asarray(states);u=np.asarray(actions).reshape(-1,7)
    error=x[1:]-reference[1:count+1];viol=np.maximum(x[1:]@plant.Gamma.T-plant.gamma,0)
    half=(plant.safe_high[:7]-plant.safe_low[:7])/2;center=(plant.safe_high[:7]+plant.safe_low[:7])/2
    normalized=np.abs((reference[1:count+1,:7]-center)/half)
    near=np.any(normalized>=.9,axis=-1);inside=np.all(normalized<.9,axis=-1)
    violation=np.any(viol>1e-8,axis=-1)
    def avg(a):return float(np.mean(a)) if len(a) else None
    metric=dict(seed=seed,sigma=sigma,planned_steps=steps,completed_steps=count,failed=failure is not None,failure=failure,
        filter_cost_version="software_box_normalized_minimal_intervention",
        tube_calibration_version="nominal_validation_only",
        rmse=float(np.sqrt(np.mean(error**2))) if count else None,
        angle_rmse=float(np.sqrt(np.mean(error[:,:7]**2))) if count else None,
        velocity_rmse=float(np.sqrt(np.mean(error[:,7:]**2))) if count else None,
        interior_rmse=float(np.sqrt(np.mean(error[inside]**2))) if inside.any() else None,
        violation_pct=100*avg(violation) if count else None,
        near_boundary_violation_pct=100*avg(violation[near]) if near.any() else None,
        near_boundary_steps=int(near.sum()),max_violation=float(viol.max()) if count else None,
        saturation_pct=100*avg(np.any(np.abs(u)>=.999*plant.limit,axis=-1)) if count else None,
        actual_control_ms_mean=avg(timing),actual_qp_ms_mean=avg(qp_times),
        outside_training_domain_pct=100/count if failure and failure.startswith("OperatingDomainExit") else 0,
        **counters)
    arrays=dict(states=x,controls=u,reference=reference,noise=noise[:count],total_ms=np.asarray(timing),
                qp_ms=np.asarray(qp_times),shift=np.asarray(shifts))
    return metric,arrays


def geometry_bounds(config,task,margin):
    geometry=config["task_geometry"][task];design=config["panda_recheck"]
    low=np.asarray(geometry["reference_q_min"]);high=np.asarray(geometry["reference_q_max"])
    center=(low+high)/2;half=(high-low)/2
    active=high-low>=design["active_q_range_threshold"]
    finalhalf=np.maximum(half+margin,design["minimum_angle_halfwidth"])
    velocity=np.maximum(np.asarray(geometry["reference_velocity_max"])+.2,design["minimum_velocity_halfwidth"])
    return dict(safe_low=np.r_[center-finalhalf,-velocity].tolist(),
                safe_high=np.r_[center+finalhalf,velocity].tolist(),active_axes=(np.flatnonzero(active)+1).tolist(),
                margin=margin,sigma=config["systems"]["franka"]["train_sigma"])


def validate(config):
    model,head=trained("control-lifted",config);plant=TaskPanda(config["systems"]["franka"])
    rows=[];selected={};design=config["panda_recheck"]
    try:
        for task in ("eight","star"):
            reference=plant.reference(task,1006)[0];candidates=[]
            for margin in design["active_margin_candidates"]:
                bounds=geometry_bounds(config,task,margin)
                plant.safe_low=np.array(bounds["safe_low"]);plant.safe_high=np.array(bounds["safe_high"])
                plant.gamma=np.r_[plant.safe_high,-plant.safe_low]
                controller=controller_factory("Det-KMPC",model,head,plant,config)
                metrics=[simulate(controller,plant,reference,s,bounds["sigma"],design["validation_steps"])[0]
                         for s in design["validation_seeds"]]
                row=dict(task=task,**bounds,near_boundary_violation_pct=metric_mean(metrics,"near_boundary_violation_pct"),
                         violation_pct=metric_mean(metrics,"violation_pct"),rmse=metric_mean(metrics,"rmse"),
                         failures=sum(r["failed"] for r in metrics),seeds=design["validation_seeds"],seed_metrics=metrics)
                rows.append(row);candidates.append(row);write_json(OUT/"task_validation.json",rows)
                print("VALIDATE26",task,margin,row["near_boundary_violation_pct"],row["failures"],flush=True)
            eligible=[r for r in candidates if not r["failures"] and r["near_boundary_violation_pct"] is not None]
            if not eligible:raise RuntimeError("No valid task candidate for "+task)
            selected[task]=min(eligible,key=lambda r:abs(r["near_boundary_violation_pct"]-design["selection_target_det_near_pct"]))
    finally:plant.close()
    config["selected_tasks"]=selected
    (OUT/"config.locked.yaml").write_text(yaml.safe_dump(config,sort_keys=False))
    write_json(OUT/"selected_tasks.json",selected)


def evaluate_case(mode,task,multiplier,config):
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        bounds=config["selected_tasks"][task];plant=TaskPanda(config["systems"]["franka"],bounds)
        model,head=trained(mode,config);linear,_=trained("linear",config)
        steps=config["panda_recheck"]["evaluation_steps"];reference=plant.reference(task,steps+6)[0]
        choices=json.loads((OUT/"baseline_tuning.json").read_text())[task]
        path=OUT/"cases"/("%s_%s_%dx.json"%(mode,task,multiplier))
        rows=json.loads(path.read_text()) if path.exists() else []
        rows=[r for r in rows if r["method"]!="Det-KMPC+Filter"
              or r.get("filter_cost_version")=="software_box_normalized_minimal_intervention"]
        rows=[r for r in rows if r["method"]!="Tube-KMPC"
              or r.get("tube_calibration_version")=="nominal_validation_only"]
        try:
            for method in METHODS:
                done={r["seed"] for r in rows if r["method"]==method}
                chosen=linear if method in ("DKUC","Tube-KMPC","ESO-KMPC") else model
                controller=controller_factory(method,chosen,head,plant,config,choices)
                for seed in config["panda_recheck"]["mc_seeds"]:
                    if seed in done:continue
                    row,arrays=simulate(controller,plant,reference,seed,bounds["sigma"]*multiplier,steps)
                    row.update(mode=mode,task=task,noise_multiplier=multiplier,method=method)
                    rows.append(row);write_json(path,rows)
                    if seed==config["panda_recheck"]["mc_seeds"][0]:
                        trace=OUT/"traces"/mode/task/("%s_%dx.npz"%(method,multiplier));trace.parent.mkdir(parents=True,exist_ok=True)
                        np.savez_compressed(trace,**arrays)
                    print("PANDA26",mode,task,multiplier,method,seed,row["completed_steps"],row["failure"],flush=True)
        finally:plant.close()
        return rows


def tune(config):
    model,_=trained("linear",config);_,head=trained("control-lifted",config)
    choices={};rows=[]
    for task in ("eight","star"):
        plant=TaskPanda(config["systems"]["franka"],config["selected_tasks"][task]);reference=plant.reference(task,1006)[0]
        choices[task]={}
        try:
            for method,param,values in (("Tube-KMPC","tube_quantile",(.95,.975,.99,.995)),("ESO-KMPC","eso_gain",(.05,.1,.2,.4))):
                candidates=[]
                for value in values:
                    controller=controller_factory(method,model,head,plant,config,{param:value})
                    metrics=[simulate(controller,plant,reference,s,plant.config["train_sigma"],config["panda_recheck"]["validation_steps"])[0]
                             for s in config["panda_recheck"]["validation_seeds"]]
                    row=dict(task=task,method=method,parameter=param,value=value,
                             rmse=metric_mean(metrics,"rmse"),violation_pct=metric_mean(metrics,"violation_pct"),failures=sum(r["failed"] for r in metrics))
                    if method=="Tube-KMPC":
                        row["raw_margin_per_face"]=controller.fixed_margin.tolist()
                        row["calibration_split"]="validation nominal-sigma trajectories only"
                    rows.append(row);candidates.append(row);write_json(OUT/"baseline_tuning_candidates.json",rows)
                eligible=[r for r in candidates if not r["failures"] and r["violation_pct"]<=5]
                best=min(eligible,key=lambda r:r["rmse"]) if eligible else min(candidates,key=lambda r:(r["failures"],r["violation_pct"],r["rmse"]))
                choices[task][param]=best["value"]
        finally:plant.close()
    write_json(OUT/"baseline_tuning.json",choices)


def main():
    parser=argparse.ArgumentParser();parser.add_argument("--stage",choices=("data","train","validate","tune","evaluate"),required=True);args=parser.parse_args()
    if args.stage=="data":
        if not (OUT/"config.training.yaml").exists():configure()
        config=yaml.safe_load((OUT/"config.training.yaml").read_text())
        jobs=[(s,n,config) for s,n in config["systems"]["franka"]["trajectories"].items()]
        with ProcessPoolExecutor(max_workers=2) as pool:rows=list(pool.map(collect,*zip(*jobs)))
        write_json(OUT/"data_summary.json",rows)
    else:
        config=yaml.safe_load((OUT/("config.locked.yaml" if args.stage in ("tune","evaluate") else "config.training.yaml")).read_text())
        if args.stage=="train":
            with ProcessPoolExecutor(max_workers=2) as pool:list(pool.map(train,("control-lifted","bilinear","linear"),[config]*3))
        elif args.stage=="validate":validate(config)
        elif args.stage=="tune":tune(config)
        else:
            jobs=[(m,t,b,config) for m in ("control-lifted","bilinear") for t in ("eight","star") for b in (1,3)]
            rows=[]
            with ProcessPoolExecutor(max_workers=4) as pool:
                for result in pool.map(evaluate_case,*zip(*jobs)):
                    rows.extend(result);write_json(OUT/"control_all_seeds.json",rows)
            write_json(OUT/"completed_evaluation.json",dict(attempted=len(rows),failed=sum(r["failed"] for r in rows)))


if __name__=="__main__":main()
