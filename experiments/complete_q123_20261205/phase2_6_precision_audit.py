"""Same frozen physical QP at strict and realtime tolerances, in both noise regimes."""

import os
for key in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"):os.environ[key]="1"
import copy
import numpy as np
import yaml
from phase2_6_panda import ROOT,OUT,TaskPanda,trained,controller_factory,geometry_bounds,write_json
from panda_realtime_qp import RealtimeQP
from envs import bounded_noise


class CaptureQP:
    def __init__(self,original):self.original=original
    def __getattr__(self,name):return getattr(self.original,name)
    def solve(self,*args):
        self.arguments=tuple(np.array(a,copy=True) for a in args)
        return self.original.solve(*args)


def main():
    cfg=yaml.safe_load((OUT/("config.locked.yaml" if (OUT/"config.locked.yaml").exists() else "config.training.yaml")).read_text())
    model,head=trained("control-lifted",cfg)
    rows=[]
    for task in ("eight","star"):
        bounds=cfg.get("selected_tasks",{}).get(task,geometry_bounds(cfg,task,.006))
        plant=TaskPanda(cfg["systems"]["franka"],bounds)
        reference=plant.reference(task,1006)[0]
        try:
            for multiplier in (1,3):
                sigma=plant.config["train_sigma"]*multiplier
                perturbations=bounded_noise(np.random.default_rng(2026122604),(6,14),sigma)
                for sample,(k,perturbation) in enumerate(zip((0,50,125,250,375,500),perturbations)):
                    controller=controller_factory("CC-KMPC",model,head,plant,cfg)
                    if multiplier>1:
                        controller.ood.shift=np.eye(14)*(sigma**2-plant.config["train_sigma"]**2)
                    controller.qp=CaptureQP(controller.qp)
                    x=reference[k]+perturbation
                    controller.compute(x,reference[k:k+6])
                    args=controller.qp.arguments
                    settings=copy.deepcopy(cfg["controller"])
                    settings.update(eps_abs=1e-8,eps_rel=1e-8,max_iter=100000,polish=True)
                    strict=RealtimeQP(controller.qp.nu,controller.qp.ns,settings,controller.qp.D)
                    precise,_,strict_info=strict.solve(*args)
                    # Replay a second copy at the exact same cold-start point.
                    realtime=RealtimeQP(controller.qp.nu,controller.qp.ns,cfg["controller"],controller.qp.D)
                    approximate,_,info=realtime.solve(*args)
                    gain=model.gains(x)
                    a=approximate[:7]/gain;b=precise[:7]/gain
                    torque_gap=np.abs((a-b)*plant.scale)
                    next_gap=plant.step(x,a)-plant.step(x,b)
                    row=dict(task=task,noise_multiplier=multiplier,sample=sample,reference_index=k,
                        physical_torque_gap_max_nm=float(torque_gap.max()),
                        induced_next_state_gap_max=float(np.max(np.abs(next_gap))),
                        induced_next_state_gap_over_sigma=float(np.max(np.abs(next_gap))/sigma),
                        strict_status=strict_info["status"],realtime_status=info["status"],
                        realtime_iterations=info["iterations"],strict_iterations=strict_info["iterations"],
                        strict_solution_valid=not strict_info["iteration_limit_warning"],
                        conditioning=realtime.scaling_audit)
                    rows.append(row);write_json(OUT/"precision_audit.json",rows)
                    print("PRECISION26",task,multiplier,sample,row["physical_torque_gap_max_nm"],row["induced_next_state_gap_over_sigma"],flush=True)
        finally:plant.close()
    write_json(OUT/"precision_audit_summary.json",dict(samples=len(rows),
        maximum_physical_torque_gap_nm=max(r["physical_torque_gap_max_nm"] for r in rows),
        maximum_induced_state_gap_over_sigma=max(r["induced_next_state_gap_over_sigma"] for r in rows),
        all_strict_solutions_converged=all(r["strict_solution_valid"] for r in rows),
        note="Torque and state noise have different units; report physical torque difference and its one-step state effect relative to sigma separately."))


if __name__=="__main__":main()
