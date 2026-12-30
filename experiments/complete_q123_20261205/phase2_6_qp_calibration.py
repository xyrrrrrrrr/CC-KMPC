"""Offline conditioning selection on fixed validation QPs, with strict references."""

import os
for key in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"):os.environ[key]="1"
import copy
import numpy as np
import yaml
from phase2_6_panda import OUT,TaskPanda,trained,controller_factory,geometry_bounds,write_json
from phase2_6_precision_audit import CaptureQP
from panda_realtime_qp import RealtimeQP
from envs import bounded_noise


def main():
    cfg=yaml.safe_load((OUT/("config.locked.yaml" if (OUT/"config.locked.yaml").exists() else "config.training.yaml")).read_text())
    model,head=trained("control-lifted",cfg)
    samples=[]
    for task in ("eight","star"):
        plant=TaskPanda(cfg["systems"]["franka"],cfg.get("selected_tasks",{}).get(task,geometry_bounds(cfg,task,.006)))
        ref=plant.reference(task,1006)[0]
        try:
            for multiplier in (1,3):
                sigma=plant.config["train_sigma"]*multiplier
                draws=bounded_noise(np.random.default_rng(2026122604),(6,14),sigma)
                for k,noise in zip((0,50,125,250,375,500),draws):
                    c=controller_factory("CC-KMPC",model,head,plant,cfg);c.qp=CaptureQP(c.qp)
                    if multiplier>1:c.ood.shift=np.eye(14)*(sigma**2-plant.config["train_sigma"]**2)
                    x=ref[k]+noise;c.compute(x,ref[k:k+6]);args=c.qp.arguments
                    strict_settings=dict(cfg["controller"],eps_abs=1e-8,eps_rel=1e-8,max_iter=100000,polish=True)
                    strict=RealtimeQP(c.qp.nu,c.qp.ns,strict_settings,c.qp.D)
                    exact,_,status=strict.solve(*args)
                    assert not status["iteration_limit_warning"]
                    gain=model.gains(x)
                    samples.append(dict(task=task,multiplier=multiplier,x=x,sigma=sigma,gain=gain,
                        exact=exact,exact_next=plant.step(x,exact[:7]/gain),args=args,
                        base_D=c.qp.D/cfg["controller"].get("input_unit_factor",1.)))
        finally:plant.close()
    candidates=[]
    for factor in (1.,3.):
        for rho in (.03,.1,.3,1.):
            for slack_factor in (.01,.1):
                adaptive=False
                settings=dict(cfg["controller"],rho=rho,adaptive_rho=adaptive,
                              slack_unit_factor=slack_factor,objective_unit_scale=100.)
                gaps=[];torques=[];iterations=[];warnings=0
                plant=TaskPanda(cfg["systems"]["franka"])
                try:
                    for sample in samples:
                        qp=RealtimeQP(35,140,settings,sample["base_D"]*factor)
                        u,_,status=qp.solve(*sample["args"])
                        physical_gap=np.max(np.abs((u[:7]-sample["exact"][:7])/sample["gain"]*plant.scale))
                        state_gap=np.max(np.abs(plant.step(sample["x"],u[:7]/sample["gain"])-sample["exact_next"]))/sample["sigma"]
                        torques.append(float(physical_gap));gaps.append(float(state_gap));iterations.append(status["iterations"])
                        warnings+=int(status["iteration_limit_warning"])
                finally:plant.close()
                row=dict(input_unit_factor=factor,rho=rho,adaptive_rho=adaptive,
                    slack_unit_factor=slack_factor,objective_unit_scale=100.,
                    max_state_effect_over_sigma=max(gaps),max_physical_torque_gap_nm=max(torques),
                    mean_iterations=float(np.mean(iterations)),iteration_warnings=warnings,samples=len(samples))
                candidates.append(row);write_json(OUT/"qp_conditioning_candidates.json",candidates)
                print("QP_CALIBRATION",row,flush=True)
    valid=[r for r in candidates if r["max_state_effect_over_sigma"]<.02 and r["iteration_warnings"]==0]
    if not valid:
        write_json(OUT/"qp_conditioning_selected.json",dict(passed=False,
                    best=min(candidates,key=lambda r:r["max_state_effect_over_sigma"])))
        raise RuntimeError("No 600-iteration conditioning candidate met precision target")
    best=min(valid,key=lambda r:r["mean_iterations"])
    cfg["controller"].update({k:best[k] for k in ("input_unit_factor","rho","adaptive_rho","slack_unit_factor","objective_unit_scale")})
    (OUT/"config.training.yaml").write_text(yaml.safe_dump(cfg,sort_keys=False))
    write_json(OUT/"qp_conditioning_selected.json",dict(passed=True,selected=best,
              selection="Among validation fixed QPs with induced state difference <0.02sigma and no iteration limit, minimum mean iterations",
              physical_qp_changed=False))


if __name__=="__main__":main()
