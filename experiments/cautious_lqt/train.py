"""Trajectory pilot; launch from repository root with PYTHONPATH=experiments."""
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
import json
import numpy as np
import torch
from rkvae import System, collect, make_net, losses
from model import ProbKoopmanStage1, JacobianBlockCovHead

OUT=Path('results/cautious_lqt_pilot')
MODES=('bilinear','control-lifted')
VARIANTS=('damped','plain','legacy','deterministic')

def trajectories(system):
    env=System(system)
    try:
        for tag,count,seed in [('train',128,2),('val',48,10002)]:
            path=OUT/f'{system}_{tag}.npy'
            if not path.exists():
                data=collect(env,count,24,.002,seed,franka_init_position_width=.35,franka_init_velocity_width=.15)
                np.save(path,data)
    finally:
        env.close()

def tensor_data(system,tag,n,m):
    data=torch.from_numpy(np.load(OUT/f'{system}_{tag}.npy'))
    u=data[:-1,:,:m]/(8 if n==2 else .3)
    return data[:,:,m:],u,data

def fit(job):
    system,mode,variant=job
    torch.set_num_threads(1)
    torch.manual_seed(2)
    n,m=(2,1) if system in ('damping','unstable') else (14,7)
    x,u,raw=tensor_data(system,'train',n,m)
    xv,uv,_=tensor_data(system,'val',n,m)
    legacy=variant=='legacy'
    tag=f'{system}_{mode}_{variant}'
    if legacy:
        model=make_net(dict(n=n,m=m,latent=20,input_scale=[8 if n==2 else .3]*m),'cpu')
        branch='lifted' if mode=='control-lifted' else mode
        encode=lambda v:model.encode_only(v)[:2]
        lift=lambda v:torch.cat((v,encode(v)[0]),-1)
        predict=lambda z,a:model.predict(z,a,branch)
        decode=model.decode
    else:
        model=ProbKoopmanStage1(n,m,mode).double()
        encode,lift,predict,decode=model.encode,model.lift,model,model.decoder
    opt=torch.optim.Adam(model.parameters(),lr=.002)
    for epoch in range(40):
        for ids in torch.randperm(x.shape[1]).split(16):
            if legacy:
                loss=losses(model,raw[:,ids],branch)[0]
            else:
                loss=model.objective(x[:-1,ids],u[:,ids],x[1:,ids],
                    lambda_damp=float(variant=='damped'),deterministic=variant=='deterministic')
            if not loss.isfinite():
                raise FloatingPointError((tag,epoch,loss.item()))
            opt.zero_grad()
            loss.backward()
            opt.step()
    model.eval().requires_grad_(False)
    model.zero_grad(set_to_none=True)
    scale=torch.tensor([np.pi,8.] if n==2 else [.6,.7,.7,.9,.4,.7,.4]+[1.]*7)
    with torch.no_grad():
        v=xv[:-1].flatten(0,1)
        mu,lv=encode(v)
        pred=predict(lift(xv[:-1]),uv)
        one=((pred[...,:n]-xv[1:])*scale).square().mean()
        roll=lift(xv[:-10])
        for i in range(10):
            roll=predict(roll,uv[i:i+len(roll)])
        ten=((roll[...,:n]-xv[10:])*scale).square().mean()
        sigma=(.5*lv).exp()
        rec=((decode(mu)-v)*scale).square().mean()
    if legacy:
        J=torch.vmap(torch.func.jacrev(lambda state:encode(state)[0]))(v)
    else:
        J=model.encoder_mean_jacobian(v)
    record=dict(one=one.item(),ten=ten.item(),rec=rec.item(),sigma=sigma.mean().item(),
                std=sigma.std(unbiased=False).item(),jac=J.norm(dim=(-2,-1)).mean().item())
    if variant in ('damped','deterministic'):
        torch.save(model.state_dict(),OUT/f'{tag}.pt')
    if variant=='damped':
        record['cov']={}
        for kind in ('diag','lowrank_diag'):
            torch.manual_seed(42)
            head=JacobianBlockCovHead(model,kind).double()
            opt=torch.optim.Adam(head.parameters(),lr=.003)
            for epoch in range(32):
                for ids in torch.randperm(x.shape[1]).split(16):
                    z=lift(x[:-1,ids])
                    p=predict(z,u[:,ids])
                    args=head.components(model,z,u[:,ids],p)
                    loss=head.scores(lift(x[1:,ids])-p,*args)[0].mean()
                    if not loss.isfinite():
                        raise FloatingPointError((tag,'cov',epoch,loss.item()))
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
            with torch.no_grad():
                args=head.components(model,lift(xv[:-1]),uv,pred)
                record['cov'][kind]=[v.mean().item() for v in head.scores(lift(xv[1:])-pred,*args)]
                torch.save(head.state_dict(),OUT/f'{tag}_{kind}.pt')
    (OUT/f'{tag}.json').write_text(json.dumps(record,allow_nan=False))

if __name__=='__main__':
    OUT.mkdir(exist_ok=True)
    for system in ('damping','franka'):
        trajectories(system)
    with ProcessPoolExecutor(8) as pool:
        list(pool.map(fit,product(('damping','franka'),MODES,VARIANTS)))


