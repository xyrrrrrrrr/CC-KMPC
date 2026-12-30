"""Independent validation/test of the untrained lightweight residual filter."""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'): os.environ[key]='1'
from pathlib import Path
import numpy as np
import torch
from tsmc_control_diagnose import *
from tsmc_residual_filter_lite import ResidualFilter

ROOT=Path('results/tsmc_control_sweep_20261201')
OUT=Path('results/tsmc_lite_validation_20261202')

class Lite(BatchController):
    def __init__(self,path,config,mode,param):
        super().__init__(path,dict(config,uncertainty=0.,alpha=param if mode=='fixed' else 0.))
        self.mode,self.param=mode,param
        a=np.load(path.parent/'covariance_calibration.npz')
        self.constant=self.cov(a['train_z'],a['train_u']).mean(0)
    def cov(self,z,u):
        with torch.no_grad():
            return self.scalar.model.covariance(torch.as_tensor(z,dtype=torch.float64),torch.as_tensor(u,dtype=torch.float64)).numpy()
    def reset(self,n):
        super().reset(n)
        self.filters=[ResidualFilter(self.constant,self.param) for _ in range(n)] if self.mode in ('constant','diagonal','full') else []
    def action(self,x,zr,zn):
        u,p,s=super().action(x,zr,zn)
        self.noise=self.cov(self.lift(x),(u/8)[:,None])
        return u,p,s
    def update(self,x,p):
        if not self.filters: return super().update(x,p)
        d=self.lift(x)-p
        for j,f in enumerate(self.filters):
            noise=self.constant if self.mode=='constant' else self.noise[j]
            if self.mode=='diagonal': noise=np.diag(np.diag(noise))
            self.rhat[j]=f.update(d[j],noise)

def run(sigma,config,mode,param,seed,n):
    ctrl=Lite(checkpoint(ROOT,sigma),config,mode,param)
    rows=[]
    for i,(task,m) in enumerate(conditions()):
        scene=scenarios(seed+i,n,400,sigma,task,m)
        rr,aa=simulate_batch(ctrl,scene)
        for r in rr: r.update(seed=seed+i,task=task,mismatch=m)
        rows.extend(rr)
    return rows

def main():
    torch.set_num_threads(1)
    OUT.mkdir(exist_ok=False)
    selection=read(Path('results/tsmc_control_diagnose_20261201/selection.json'))
    protocol=dict(sigmas=[.02,.04],validation_seed=2100001,test_seed=2200001,steps=400,
        validation_trials_per_condition=8,test_trials_per_condition=32,
        q_candidates=[0.,1e-6,1e-4,1e-2],alpha_candidates=[.002,.02,.1,.5],
        conditions=conditions(),selection='Minimum mean failure-penalized validation cost; lock before test',
        control='Prior base configuration; uncertainty weight zero; same control settings for all filters',
        covariance='Mean predicted covariance at training calibration pairs only; P0=diag(mean covariance)',
        source_hash=digest(__file__))
    write(OUT/'protocol.json',protocol)
    reports=[]
    for sigma in protocol['sigmas']:
        config=selection[tag(sigma)]['base']['config']; candidates=[]; chosen={}
        for mode in ('off','fixed','constant','diagonal','full'):
            params=[0.] if mode=='off' else protocol['alpha_candidates'] if mode=='fixed' else protocol['q_candidates']
            records=[]
            for param in params:
                rows=run(sigma,config,mode,param,2100001,8)
                records.append(dict(mode=mode,param=param,cost=average(rows)['cost']))
            chosen[mode]=min(records,key=lambda r:r['cost'])['param'];candidates.extend(records)
            print('validation',sigma,mode,chosen[mode],flush=True)
        write(OUT/f'selection_{tag(sigma)}.json',dict(config=config,candidates=candidates,chosen=chosen))
        tests={}
        for mode,param in chosen.items():
            rows=run(sigma,config,mode,param,2200001,32);tests[mode]=rows
            write(OUT/f'test_{tag(sigma)}_{mode}.json',dict(param=param,trials=rows))
            reports.append(dict(sigma=sigma,mode=mode,param=param,summary=average(rows)))
            print('test',sigma,mode,average(rows)['cost'],flush=True)
        comparisons=[dict(baseline=b,candidate='full',metrics={k:bootstrap(tests[b],tests['full'],k) for k in ('cost','failed','tail_angle_rmse')}) for b in ('off','fixed','constant','diagonal')]
        write(OUT/f'comparisons_{tag(sigma)}.json',comparisons)
    write(OUT/'report.json',reports)

if __name__=='__main__': main()
