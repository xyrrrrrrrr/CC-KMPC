"""Paired diagnostic closed-loop trials; one simulator per worker at a time."""
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import sys
import json
import time
import numpy as np
import torch
from train import OUT, MODES
from controller import CautiousLQTController
from model import ProbKoopmanStage1, JacobianBlockCovHead
from rkvae import System, franka_reference, normalized_cost_matrices

def initialize(env,mode,variant,kappa,rollout,shift,task):
    sysname='unstable' if task=='unstable' else env.name
    model=ProbKoopmanStage1(env.n,env.m,mode).double()
    tag='deterministic' if variant=='V1' else 'damped'
    model.load_state_dict(torch.load(OUT/f'{sysname}_{mode}_{tag}.pt',weights_only=True))
    head=JacobianBlockCovHead(model).double()
    head.load_state_dict(torch.load(OUT/f'{sysname}_{mode}_damped_lowrank_diag.pt',weights_only=True))
    q,r,Q,R,_=normalized_cost_matrices(env,{},mode,.02)
    if env.n==2:
        lo,hi=-env.scale,env.scale
        if task=='boundary':
            lo,hi=np.array([-.18,-1.]),np.array([.18,1.])
    else:
        lo=np.r_[env.env.joint_low,env.env.joint_vel_low]
        hi=np.r_[env.env.joint_high,env.env.joint_vel_high]
    controller=CautiousLQTController(model.eval(),head.eval(),Q,R,Q,env.norm(lo),env.norm(hi),
             enable_cautious_cov=variant in ('V3','V4'),kappa_safe=kappa,
             jacobian_rollout_mode=rollout,delta_sigma_v=np.eye(env.n)*(.005**2-.002**2) if shift else None)
    return controller,lo,hi,r

def run(job):
    task,mode,variant,sigma,kappa,rollout,shift,group=job
    torch.set_num_threads(1)
    franka=task in ('eight','star')
    env=System('franka' if franka else 'damping')
    ctrl,lo,hi,r=initialize(env,mode,variant,kappa,rollout,shift,task)
    steps=200 if franka else 100
    rows=[]
    try:
        for seed in range(10001+group*5,10006+group*5):
            rng=np.random.default_rng(seed)
            x=env.reset(rng,broad=seed%2==0,angle_limit=2.).copy()
            if task=='boundary':
                x=env.set(np.array([.17,0.]))
            if task=='unstable':
                from gym_env.pendulum import PendulumEnv
                gym=PendulumEnv()
                gym.reset_state(x)
            if franka:
                refs,targets=franka_reference(env,x,steps,task)
                env.set(x)
            else:
                refs=np.zeros((steps+1,2))
                if task=='boundary':
                    refs[:,0]=.18
            normalized=env.norm(np.concatenate((refs,np.repeat(refs[-1:],8,axis=0))))
            ctrl.reset()
            log=[]
            ratios=[]
            costs=[]
            for k in range(steps):
                u=ctrl.compute_control(env.norm(x),normalized[k:k+9])*env.limit
                diag=ctrl.diag
                if task=='unstable':
                    x=gym.step(float(u[0]))[0]+sigma*rng.standard_normal(2)*env.scale
                    gym.reset_state(x)
                else:
                    x,_=env.step(u,sigma,rng)
                err=x-refs[k+1]
                if not franka:
                    err[0]=(err[0]+np.pi)%(2*np.pi)-np.pi
                costs.append(float(err @ np.diag(([5.,.01] if not franka else [10.]*10+[0.]*4)) @ err + u@r@u))
                squared=err@err
                metric=np.sum((env.env.get_state()[:3]-targets[k+1])**2) if franka else err[0]**2
                violation=np.maximum(np.maximum(lo-x,x-hi),0).max()
                log.append([metric,u@r@u,violation,squared,diag['trace'],diag['adj'],*diag['timing']])
                ratios.extend(diag['ratios'])
            data=np.array(log)
            if not np.isfinite(data).all():
                raise FloatingPointError(job)
            tail=data[-20:,3].mean()
            rows.append(dict(seed=seed,cost=np.mean(costs),rmse2=data[:,0].mean(),effort=data[:,1].mean(),
                violation=100*np.mean(data[:,2]>0),maxvio=data[:,2].max(),tail=tail,
                success=100.*(tail<=.01),trace=data[:,4].mean(),maxtrace=data[:,4].max(),
                adj=data[:,5].mean(),maxadj=data[:,5].max(),ms=data[:,-1].mean()))
            if not franka and task!='boundary' and sigma==.005 and variant=='V3' and not shift:
                rows[-1]['ratios']=ratios
    finally:
        env.close()
    name='_'.join(map(str,job))
    (OUT/'trials'/f'{name}.json').write_text(json.dumps(dict(job=job,rows=rows),allow_nan=False))

def suite():
    for task in ('damping','eight','star','boundary','unstable'):
        groups=1 if task in ('eight','star') else 10
        # Both modes for latency and representation. Core control uses bilinear.
        for group in range(groups):
            for sigma in ((.005,) if task in ('boundary','unstable') else (0.,.002,.005)):
                if task=='boundary':
                    for kappa in (0.,.5,1.,1.5,2.):
                        yield task,'bilinear','V4',sigma,kappa,'closed_loop',False,group
                    continue
                variants=('V3',) if task=='unstable' else (('V1','V2','V3','V4') if sigma==.005 else ('V4',))
                for variant in variants:
                    rolls=('open_loop','closed_loop') if task in ('damping','unstable') and variant=='V3' else ('closed_loop',)
                    for rollout in rolls:
                        shifts=(False,True) if task!='unstable' and sigma==.005 and variant in ('V3','V4') and rollout=='closed_loop' else (False,)
                        for shift in shifts:
                            yield task,'bilinear',variant,sigma,1.5 if variant=='V4' else 0.,rollout,shift,group

if __name__=='__main__':
    (OUT/'trials').mkdir(exist_ok=True)
    jobs=[job for job in suite() if ('unstable' in job)==('--unstable' in sys.argv)]
    with ProcessPoolExecutor(12) as pool:
        list(pool.map(run,jobs))


