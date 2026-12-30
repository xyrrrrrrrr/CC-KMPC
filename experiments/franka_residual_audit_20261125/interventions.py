"""Controlled interventions on residual gain, direction and predictor."""
import argparse
import copy
import json
from pathlib import Path
import time
import numpy as np
import pybullet as pb

from audit import Study, BASE, OUT, ROOT, write_json, ridge_predict, verify_frozen
from feasibility import HORIZON
from noise_sweep import sigma_tag


def configs():
    result={"none":{"eta":0.,"gain":10.,"mode":"lag"}}
    for eta in [.01,.1,.5,1.,2.,5.,10.,-1.,-5.]:
        result[f"lag_{eta:g}"]={"eta":eta,"gain":10.,"mode":"lag"}
    for mode in ["position","ema","predictor","oracle"]:
        result[mode+"_1"]={"eta":1.,"gain":10.,"mode":mode}
    # Approximate amplitude match to the full-residual eta=1 intervention;
    # position-only inversion otherwise produces about 30x larger commands.
    result['position_0.03']={"eta":.03,"gain":10.,"mode":"position"}
    for gain in [1.,2.,5.]:
        for eta in [0.,1.]:
            result[f"base{gain:g}_eta{eta:g}"]={"eta":eta,"gain":gain,"mode":"lag"}
    return result


def rollout(s,task,seed,sigma,cfg,save=None):
    ref,target,zref=s.reference(task,seed)
    s.reset_simulation(); rng=np.random.default_rng(seed); s.system.reset(rng)
    x=s.system.set(ref[0]); residual=np.zeros(s.h); filtered=np.zeros(s.m)
    pos_inverse=np.linalg.pinv(s.B[:7])
    predictor=None
    if cfg["mode"]=="predictor":
        with np.load(OUT/"predictors"/sigma_tag(sigma)/task/"current_state_input.npz") as f:
            predictor={k:f[k].copy() for k in f.files}
    states=[x.copy()]; controls=[]; noises=[]; corrections=[]; positions=[]; residuals=[]
    cost=0.; start=time.time()
    actuator_offset=np.asarray(cfg.get("actuator_offset",np.zeros(7)))
    for k in range(HORIZON):
        positions.append(s.system.env.get_state()[:3])
        z,gx=s.encode(x)
        nominal=cfg["gain"]*(s.K@(z-zref[min(k+1,HORIZON-1)]))
        u0=np.clip(s.input_scale*(nominal/gx),-s.system.limit,s.system.limit)
        applied0=u0/s.input_scale*gx
        mode=cfg["mode"]
        if mode=="lag":
            correction=-cfg["eta"]*s.Binv@residual
        elif mode=="position":
            correction=-cfg["eta"]*pos_inverse@residual[:7]
        elif mode=="ema":
            correction=-cfg["eta"]*filtered
        elif mode=="predictor":
            correction=-cfg["eta"]*ridge_predict(predictor,np.r_[z,applied0])
        elif mode=="oracle":
            # Diagnostic access to deterministic simulator dynamics. This
            # uses no future process-noise draw and is not a learned policy.
            saved=pb.saveState(physicsClientId=s.system.env.client)
            s.system.env.step(np.clip(u0+actuator_offset,-s.system.limit,s.system.limit))
            clean=s.encode(s.system.state())[0]
            pb.restoreState(saved,physicsClientId=s.system.env.client)
            pb.removeState(saved,physicsClientId=s.system.env.client)
            correction=-cfg["eta"]*s.Binv@(clean-(s.A@z+s.B@applied0))
        else:
            raise ValueError(mode)
        xi=nominal+correction
        u=np.clip(s.input_scale*(xi/gx),-s.system.limit,s.system.limit)
        applied=u/s.input_scale*gx
        if np.any(actuator_offset):
            actual=np.clip(u+actuator_offset,-s.system.limit,s.system.limit)
            s.system.env.step(actual)
            v=sigma*rng.standard_normal(s.n)*s.system.scale
            xn=s.system.set(s.system.state()+v)
        else:
            xn,v=s.system.step(u,sigma,rng)
        residual=s.encode(xn)[0]-(s.A@z+s.B@applied)
        filtered=.95*filtered+.05*(s.Binv@residual)
        e=x-ref[k]; cost+=float(e@s.Q@e+u@s.R@u)
        states.append(xn.copy()); controls.append(u.copy()); noises.append(v.copy())
        corrections.append(s.input_scale/gx*correction); residuals.append(residual.copy()); x=xn
        if not np.isfinite(x).all() or np.linalg.norm(x)>1e4:
            break
    e=x-ref[min(len(controls)-1,HORIZON-1)]; cost+=float(e@s.Q@e)
    states,controls,positions=np.asarray(states),np.asarray(controls),np.asarray(positions)
    dist=np.linalg.norm(positions-target[:len(positions)],axis=1)
    crms=float(np.sqrt(np.mean(np.asarray(corrections)**2)))
    urms=float(np.sqrt(np.mean(controls**2)))
    row={"seed":seed,"completed":len(controls)==HORIZON,"cost":cost,
         "position_rmse_m":float(np.sqrt(np.mean(dist**2))),
         "joint_position_rmse":float(np.sqrt(np.mean((states[:-1,:7]-ref[:len(controls),:7])**2))),
         "input_jitter_rms":float(np.sqrt(np.mean(np.diff(controls,axis=0)**2))),
         "saturation_fraction":float(np.mean(abs(controls)>=.3-1e-10)),
         "correction_physical_rms":crms,"input_rms":urms,"correction_input_ratio":crms/urms,
         "wall_seconds":time.time()-start}
    if save:
        np.savez_compressed(save,states=states,controls=controls,noise=noises,residual=residuals,
                            correction_physical=corrections,ee=positions,references=ref[:len(controls)],
                            targets=target[:len(controls)])
    return row


def main():
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=["parity","validation","test","offset","offset_control"])
    p.add_argument("--task",choices=["eight","star"],default="eight")
    p.add_argument("--names",nargs="+")
    p.add_argument("--trials",type=int)
    args=p.parse_args(); OUT.mkdir(parents=True,exist_ok=True)
    verify_frozen(BASE); s=Study(BASE)
    try:
        if args.stage=="parity":
            out=OUT/"parity.npz"
            row=rollout(s,"eight",10001,.005,{"mode":"lag","eta":.01,"gain":10.},out)
            with np.load(out) as a,np.load(BASE/"test/fixed_eta001/eight/trial_000.npz") as b:
                checks={k:float(np.max(abs(a[k]-b[k]))) for k in ["states","controls","residual","ee","noise","references"]}
            write_json(OUT/"parity.json",{"checks":checks,"metrics":row})
            assert max(checks.values())<1e-12,checks
            print(checks,flush=True); return
        candidates=configs(); names=args.names or list(candidates)
        sigmas=[.005,.02]; seed=2400001 if args.stage=="validation" else 30001
        trials=args.trials or (3 if args.stage=="validation" else 10)
        if args.stage in ["offset","offset_control"]:
            sigmas=[.0005,.005]; seed=35001; trials=args.trials or 5
            candidates={k:v for k,v in candidates.items() if k in ["none","lag_0.01","lag_1","ema_1","oracle_1"]}
            for c in candidates.values():
                c["gain"]=5.
                if args.stage=="offset":
                    c["actuator_offset"]=(.03*np.array([1,-1,1,-1,1,-1,1])).tolist()
            names=args.names or list(candidates)
        for sigma in sigmas:
            for name in names:
                cfg=candidates[name]
                folder=OUT/args.stage/sigma_tag(sigma)/args.task/name
                folder.mkdir(parents=True,exist_ok=True)
                if (folder/"metrics.json").exists():
                    print("EXISTS",folder,flush=True); continue
                rows=[]
                for j in range(trials):
                    rows.append(rollout(s,args.task,seed+j,sigma,cfg,
                        folder/f"trial_{j:03d}.npz" if args.stage!="validation" else None))
                    print(json.dumps({"stage":args.stage,"task":args.task,"sigma":sigma,"method":name,
                        "trial":j+1,"rmse_mm":rows[-1]["position_rmse_m"]*1000,"cost":rows[-1]["cost"]}),flush=True)
                result={"stage":args.stage,"task":args.task,"sigma":sigma,"method":name,
                        "config":cfg,"rows":rows,"trials":trials,"seed":seed}
                for key in rows[0]:
                    if key!="seed":
                        result[key+"_mean"]=float(np.mean([r[key] for r in rows]))
                        result[key+"_std"]=float(np.std([r[key] for r in rows]))
                write_json(folder/"metrics.json",result)
    finally:
        s.system.close()


if __name__=="__main__":
    main()
