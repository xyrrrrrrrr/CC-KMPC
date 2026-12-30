"""Shared physical penalty calibration, separately labeled from exact QP units."""

import os
for key in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"):os.environ[key]="1"
from concurrent.futures import ProcessPoolExecutor
import copy
import numpy as np
import yaml
from phase2_6_panda import OUT,TaskPanda,trained,controller_factory,simulate,geometry_bounds,write_json


def candidate(w1,w2,base):
    cfg=copy.deepcopy(base)
    cfg["controller"].update(slack_w1=w1,slack_w2=w2)
    rows=[]
    main,head=trained("control-lifted",cfg);linear,_=trained("linear",cfg)
    for task in ("eight","star"):
        bounds=geometry_bounds(cfg,task,.003)
        plant=TaskPanda(cfg["systems"]["franka"],bounds)
        ref=plant.reference(task,1006)[0]
        try:
            for multiplier in (1,3):
                for method in ("CC-KMPC","CC-KMPC-without-OOD","Det-KMPC","DKUC","Tube-KMPC","ESO-KMPC"):
                    model=linear if method in ("DKUC","Tube-KMPC","ESO-KMPC") else main
                    controller=controller_factory(method,model,head,plant,cfg,dict(tube_quantile=.99,eso_gain=.2))
                    metric,_=simulate(controller,plant,ref,3201,.002*multiplier,625)
                    metric.update(task=task,noise_multiplier=multiplier,method=method,w1=w1,w2=w2)
                    rows.append(metric)
        finally:plant.close()
    result=dict(w1=w1,w2=w2,failures=sum(r["failed"] for r in rows),
                average_violation_pct=float(np.mean([r["violation_pct"] for r in rows if r["violation_pct"] is not None])),
                average_angle_rmse=float(np.mean([r["angle_rmse"] for r in rows if r["angle_rmse"] is not None])),
                validation_seed=3201,episodes=rows)
    write_json(OUT/"penalty_validation"/("w1_%g_w2_%g.json"%(w1,w2)),result)
    print("SHARED_PENALTY",w1,w2,result["failures"],result["average_violation_pct"],result["average_angle_rmse"],flush=True)
    return result


def main():
    cfg=yaml.safe_load((OUT/"config.training.yaml").read_text())
    jobs=[(1e4,1e5,cfg),(100.,1000.,cfg),(10.,100.,cfg),(1.,100.,cfg)]
    rows=[]
    with ProcessPoolExecutor(max_workers=2) as pool:
        for result in pool.map(candidate,*zip(*jobs)):
            rows.append(result);write_json(OUT/"shared_penalty_candidates.json",rows)
    best=min(rows,key=lambda r:(r["failures"],r["average_violation_pct"],r["average_angle_rmse"]))
    cfg["controller"].update(slack_w1=best["w1"],slack_w2=best["w2"])
    (OUT/"config.training.yaml").write_text(yaml.safe_dump(cfg,sort_keys=False))
    write_json(OUT/"shared_penalty_selected.json",dict(w1=best["w1"],w2=best["w2"],
        validation_seed=3201,selection="minimum failures, then mean safety violation then angle RMSE across same six controllers and two tasks/two noise levels",
        hyperparameters_changed=True,qp_variable_units_remain_exact=True,all_seven_controllers_shared=True,
        physical_Q_R_and_model_unchanged=True))


if __name__=="__main__":main()
