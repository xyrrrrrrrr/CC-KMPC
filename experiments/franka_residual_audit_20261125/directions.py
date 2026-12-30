"""Check the learned input directions against simulator finite differences."""
import json
import numpy as np
import torch
from audit import Study, BASE, OUT, write_json
from noise_sweep import sigma_tag


def main():
    s=Study(BASE); rows=[]
    def transition(x,u):
        s.reset_simulation(); s.system.set(x); s.system.env.step(u)
        return s.system.state()
    scale=torch.from_numpy(s.system.scale); center=torch.from_numpy(s.system.center)
    def lifted_gx(x):
        xn=(x-center)/scale
        mu,_,gx=s.net.encode_only(xn)
        return torch.cat([xn,mu,gx])
    try:
        for sigma in [.005,.02]:
            parent=BASE if sigma==.005 else BASE/"noise_sweep"/sigma_tag(sigma)
            for task in ["eight","star"]:
                with np.load(parent/"test/none"/task/"trial_009.npz") as f:
                    states=f["states"].copy(); controls=f["controls"].copy()
                    noise=f["noise"].copy(); refs=f["references"].copy()
                for k in np.linspace(100,2890,12,dtype=int):
                    x=states[k]; u=controls[k]
                    actual=states[k+1]-noise[k]
                    replay=transition(x,u)
                    # Interior input derivatives separate input direction from
                    # clipping. Actual-control clipping is included below.
                    ui=np.clip(u,-.28,.28); eps=1e-4
                    ju=np.zeros((s.n,s.m)); jl=np.zeros((s.h,s.m)); fx=np.zeros((s.n,s.n))
                    for j in range(s.m):
                        d=np.eye(s.m)[j]*eps
                        plus,minus=transition(x,ui+d),transition(x,ui-d)
                        ju[:,j]=(plus-minus)/(2*eps)
                        jl[:,j]=(s.encode(plus)[0]-s.encode(minus)[0])/(2*eps)
                    for j in range(s.n):
                        d=np.eye(s.n)[j]*eps*s.system.scale[j]
                        fx[:,j]=(transition(x+d,ui)-transition(x-d,ui))/(2*eps*s.system.scale[j])
                    z,gx=s.encode(x)
                    predicted=s.B*(gx/s.input_scale)[None,:]
                    cosine=np.sum(predicted*jl,axis=0)/(np.linalg.norm(predicted,axis=0)*np.linalg.norm(jl,axis=0))
                    jac=torch.autograd.functional.jacobian(lifted_gx,torch.from_numpy(x),vectorize=True).detach().numpy()
                    jz,jgx=jac[:s.h],jac[s.h:]
                    zr=s.encode(refs[min(k+1,len(refs)-1)])[0]
                    local={}
                    for gain in [1.,2.,5.,10.]:
                        nominal=gain*(s.K@(z-zr))
                        unclipped=s.input_scale*nominal/gx
                        du=(s.input_scale/gx)[:,None]*(gain*s.K@jz)-(s.input_scale*nominal/gx**2)[:,None]*jgx
                        local[str(gain)]={"unclipped_radius":float(max(abs(np.linalg.eigvals(fx+ju@du)))),
                            "clipped_radius":float(max(abs(np.linalg.eigvals(fx+ju@(du*(abs(unclipped)<.3)[:,None]))))),
                            "saturated_coordinates":int(np.sum(abs(unclipped)>=.3))}
                    rows.append({"sigma":sigma,"task":task,"k":int(k),
                        "replay_max_physical_error":float(np.max(abs(replay-actual))),
                        "input_direction_cosines":cosine.tolist(),
                        "input_jacobian_relative_error":float(np.linalg.norm(predicted-jl)/np.linalg.norm(jl)),
                        "position_jacobian_relative_error":float(np.linalg.norm(predicted[:7]-jl[:7])/np.linalg.norm(jl[:7])),
                        "local_closed_loop":local})
        model={str(g):float(max(abs(np.linalg.eigvals(s.A+g*s.B@s.K)))) for g in [1,2,5,10]}
        summary={"anchors":len(rows),"learned_model_radius":model,
                 "input_direction_cosine_min":float(min(min(r["input_direction_cosines"]) for r in rows)),
                 "input_direction_cosine_median":float(np.median([v for r in rows for v in r["input_direction_cosines"]])),
                 "input_jacobian_relative_error_median":float(np.median([r["input_jacobian_relative_error"] for r in rows])),
                 "replay_max_error":max(r["replay_max_physical_error"] for r in rows),
                 "local_unclipped_radius_median":{str(g):float(np.median([r["local_closed_loop"][str(g)]["unclipped_radius"] for r in rows])) for g in [1.,2.,5.,10.]},
                 "rows":rows}
        write_json(OUT/"direction_checks.json",summary)
        print(json.dumps({k:v for k,v in summary.items() if k!="rows"}),flush=True)
    finally:
        s.system.close()


if __name__=="__main__":
    main()
