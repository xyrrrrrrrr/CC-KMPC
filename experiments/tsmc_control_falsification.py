"""Fixed, preregistered falsification of covariance and residual control channels.

This is a follow-up to the aligned diagnostic, with new seeds. Oracle variants
are diagnostic only and are never presented as implementable learned methods.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import itertools
import os
from pathlib import Path
import shutil
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'
import numpy as np
import torch
from tsmc_control_diagnose import BatchController, simulate_batch, checkpoint, read, write, tag, average, bootstrap, digest
from tsmc_control_validate import scenarios


class ProbeController(BatchController):
    def __init__(self,path,config,kind='dynamic',bank=None,seed=1,oracle=None,affine=False):
        super().__init__(path,config)
        self.kind=kind;self.bank=bank;self.rng=np.random.default_rng(seed)
        self.oracle=oracle;self.affine=affine
        nodes,weights=np.polynomial.legendre.leggauss(8)
        self.quad_nodes=np.array(list(itertools.product(nodes,repeat=2)))
        self.quad_weights=np.outer(weights,weights).ravel()/4

    def sensitivity(self,z):
        actual=super().sensitivity(z)
        if self.kind=='dynamic':return actual
        if self.kind=='static':return np.broadcast_to(self.bank.mean(0),actual.shape)
        if self.kind=='static_direction':
            donor=np.broadcast_to(self.bank.mean(0),actual.shape)
        elif self.kind=='shuffled_direction':
            donor=self.bank[self.rng.integers(0,len(self.bank),len(z))]
        else:raise ValueError(self.kind)
        scale=np.linalg.norm(actual,axis=(1,2))/np.maximum(np.linalg.norm(donor,axis=(1,2)),1e-30)
        return donor*scale[:,None,None]

    def action(self,x,zr,zn):
        if not self.affine:
            u,pred,sat=super().action(x,zr,zn)
        else:
            z=self.lift(x);B=self.B0+z@self.Bb.T
            q=np.broadcast_to(self.Q,(len(x),*self.Q.shape)).copy()
            if self.config['uncertainty']:q+=self.config['uncertainty']*self.sensitivity(z)
            P=np.broadcast_to(self.Pf,q.shape).copy();T=np.zeros_like(P)
            for _ in range(self.config['horizon']-1):
                PB=(P@B[...,None])[...,0];S=self.R+np.sum(B*PB,axis=1);v=PB@self.A
                PT=P+T;BtPT=np.einsum('bi,bij->bj',B,PT)
                T=self.A.T@PT-v[:,:,None]*BtPT[:,None,:]/S[:,None,None]
                P=q+self.A.T@P@self.A-v[:,:,None]*v[:,None,:]/S[:,None,None]
                P=.5*(P+np.swapaxes(P,-1,-2))
            PB=(P@B[...,None])[...,0];S=self.R+np.sum(B*PB,axis=1)
            Kx=-(PB@self.A)/S[:,None]
            Kr=-np.einsum('bi,bij->bj',B,P+T)/S[:,None]
            ff=np.sum(B*(zn-zr@self.A.T),axis=1)/np.maximum(np.sum(B**2,axis=1),1e-30)
            nominal=(np.sum(Kx*(z-zr),axis=1)+np.sum(Kr*self.rhat,axis=1)+ff)*8
            u=np.clip(nominal,-8,8);sat=abs(nominal)>8
            pred=z@self.A.T+B*(u/8)[:,None]
        if self.oracle is not None:
            sigma,mismatch=self.oracle;g,b=9.8+1.96*mismatch,1-.3*mismatch
            mu=x+.02*np.stack((x[:,1],-g*np.sin(x[:,0])-b*x[:,1]+np.cos(x[:,0])*u),-1)
            y=mu[:,None]+self.quad_nodes[None]*np.sqrt(3)*sigma*self.scalar.scale
            lifted=self.lift(y.reshape(-1,2)).reshape(len(x),len(self.quad_nodes),-1)
            self.true_previous=np.einsum('bph,p->bh',lifted,self.quad_weights)-pred
        return u,pred,sat

    def update(self,next_x,pred):
        if self.oracle is None:super().update(next_x,pred)
        else:self.rhat=self.true_previous.copy()


def make_bank(root,sigma,ctrl):
    with np.load(root/f'model_sigma_{tag(sigma)}'/'covariance_calibration.npz') as a:
        bank=BatchController.sensitivity(ctrl,a['train_z'])
    saved=np.load(root/f'model_sigma_{tag(sigma)}'/'static_sensitivity.npy')
    np.testing.assert_allclose(bank.mean(0),saved,atol=1e-12,rtol=1e-10)
    return bank


def freeze(args):
    args.output.mkdir(exist_ok=False,parents=True)
    selection=read(args.prior/'selection.json');chosen={}
    for sigma in (.02,.04):
        rows=read(args.prior/f'sigma_{tag(sigma)}'/'validation_summary.json')
        active=[r for r in rows if r['config']['static'] and r['config']['uncertainty']>0]
        chosen[tag(sigma)]=dict(base=selection[tag(sigma)]['base']['config'],
                               full=selection[tag(sigma)]['full_positive']['config'],
                               static=min(active,key=lambda r:(r['summary']['cost'],r['config_id']))['config'])
    write(args.output/'protocol.json',dict(chosen=chosen,sigmas=[.02,.04],steps=400,trials=16,
        covariance_seed_blocks=[720001,730001,740001],residual_seed_blocks=[820001,830001,840001],
        covariance_conditions=[['regulation',0.],['regulation',1.],['tracking',0.],['tracking',1.]],
        residual_conditions=[['tracking',0.],['tracking',1.]],
        static_selection='Positive lambda static configs from PREVIOUS validation only; no refitting/no new tuning',
        covariance_probe='Hold full-positive R/H/Q/lambda; alpha=0 for matched comparisons. Direction probes retain exact instantaneous Frobenius norm; donors from covariance calibration states, independent RNG; no future/test noise access.',
        residual_probe='Hold full-positive R/H/Q/lambda; vary alpha, delayed conditional-residual oracle, and constant-disturbance affine horizon gain. Oracle uses true plant expectation at PREVIOUS applied action, not future noise.',
        oracle_scope='Diagnostic oracle, not deployable learned method; one-step delay retained. Affine horizon assumes frozen coupling and constant residual, same reference feedforward.',
        evaluation='Unchanged physical cost, limits, failure rule, paired episodes; no post-test selection',
        source_sha256=digest(__file__),model_sha256={tag(s):digest(checkpoint(args.model_root,s)) for s in (.02,.04)}))
    source=args.output/'source';source.mkdir()
    for name in ['tsmc_control_falsification.py','test_tsmc_falsification.py','tsmc_control_diagnose.py','tsmc_control_validate.py','tsmc_moments.py']:
        shutil.copy2(Path(__file__).parent/name,source/name)


def worker(modelroot,output,prior,sigma,task,mismatch,seed,phase):
    torch.set_num_threads(1);root=Path(modelroot);out=Path(output)
    protocol=read(out/'protocol.json');chosen=protocol['chosen'][tag(sigma)]
    path=checkpoint(root,sigma);conf=chosen['full'];ctrl=BatchController(path,conf);bank=make_bank(root,sigma,ctrl)
    scene=scenarios(seed,16,400,sigma,task,mismatch)
    name=f'{task}_sigma_{tag(sigma)}_m_{tag(mismatch)}'
    folder=out/phase/name;folder.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(folder/f'scene_{seed}.npz',**{k:scene[k] for k in ('initial','reference','noise')})
    if phase=='covariance':
        cases={
          'tuned_base':(chosen['base'],'dynamic',None,False),
          'tuned_full':(conf,'dynamic',None,False),
          'tuned_static_active':(chosen['static'],'static',None,False),
          'matched_dynamic':(dict(conf,alpha=0.),'dynamic',None,False),
          'matched_off':(dict(conf,alpha=0.,uncertainty=0.),'dynamic',None,False),
          'matched_static':(dict(conf,alpha=0.),'static',None,False),
          'matched_static_direction':(dict(conf,alpha=0.),'static_direction',None,False),
          'matched_shuffled_direction':(dict(conf,alpha=0.),'shuffled_direction',None,False)}
    else:
        cases={
          'off':(dict(conf,alpha=0.),'dynamic',None,False),
          'slow':(dict(conf,alpha=.002),'dynamic',None,False),
          'original':(dict(conf,alpha=.02),'dynamic',None,False),
          'oracle_delayed':(dict(conf,alpha=0.),'dynamic',(sigma,mismatch),False),
          'affine_slow':(dict(conf,alpha=.002),'dynamic',None,True),
          'affine_oracle_delayed':(dict(conf,alpha=0.),'dynamic',(sigma,mismatch),True)}
    results={}
    for method,(c,kind,oracle,affine) in cases.items():
        p=ProbeController(path,c,kind,bank,seed+1000000,oracle,affine)
        rows,arrays=simulate_batch(p,scene)
        for j,count in enumerate(arrays['counts']):
            x=arrays['states'][j,:count+1];u=arrays['controls'][j,:count]
            g,b=9.8+1.96*mismatch,1-.3*mismatch
            nominal=x[:-1]+.02*np.stack((x[:-1,1],-g*np.sin(x[:-1,0])-b*x[:-1,1]+np.cos(x[:-1,0])*u),-1)
            np.testing.assert_allclose(x[1:]-nominal,scene['noise'][j,:count],atol=2e-12,rtol=1e-10)
            assert np.max(abs(u),initial=0)<=8
            rows[j]['seed']=seed
        write(folder/f'{method}_{seed}.json',dict(config=c,kind=kind,oracle=oracle,affine=affine,trials=rows))
        np.savez_compressed(folder/f'{method}_{seed}.npz',**arrays)
        results[method]=rows
    return dict(phase=phase,condition=name,sigma=sigma,task=task,mismatch=mismatch,seed=seed,results=results)


def summarize(out,phase,records):
    groups={};summaries=[];comparisons=[];mix={}
    for r in records:
        key=(r['sigma'],r['task'],r['mismatch']);d=groups.setdefault(key,{})
        for m,rows in r['results'].items():d.setdefault(m,[]).extend(rows)
    pairs=([('tuned_base','tuned_full'),('tuned_static_active','tuned_full'),('matched_off','matched_dynamic'),
            ('matched_static','matched_dynamic'),('matched_static_direction','matched_dynamic'),
            ('matched_shuffled_direction','matched_dynamic')]
           if phase=='covariance' else [('off','slow'),('off','original'),('off','oracle_delayed'),
                  ('off','affine_slow'),('off','affine_oracle_delayed'),('slow','oracle_delayed'),
                  ('oracle_delayed','affine_oracle_delayed')])
    keys=['cost','energy','failed','tail_angle_rmse','tail_angle_std','tail_q99','input_increment_rms']
    for (sigma,task,mismatch),methods in sorted(groups.items()):
        for m,rows in methods.items():
            rows.sort(key=lambda r:(r['seed'],r['trial']))
            summaries.append(dict(sigma=sigma,task=task,mismatch=mismatch,method=m,episodes=len(rows),summary=average(rows)))
            mix.setdefault(sigma,{}).setdefault(m,[]).append(rows)
        for b,c in pairs:
            comparisons.append(dict(sigma=sigma,task=task,mismatch=mismatch,baseline=b,candidate=c,
                                    metrics={k:bootstrap(methods[b],methods[c],k) for k in keys}))
    aggregates=[]
    for sigma,methods in mix.items():
        for b,c in pairs:
            metrics={}
            for key in keys:
                a=np.array([[r[key] if r[key] is not None else np.nan for r in rows] for rows in methods[b]])
                d=np.array([[r[key] if r[key] is not None else np.nan for r in rows] for rows in methods[c]])
                mask=np.isfinite(a)&np.isfinite(d);aa=a[mask].mean();dd=d[mask].mean()
                rng=np.random.default_rng(920001);idx=rng.integers(0,48,(4000,len(a),48));gr=np.arange(len(a))[None,:,None]
                av=a[gr,idx];dv=d[gr,idx];valid=np.isfinite(av)&np.isfinite(dv)
                av=np.nanmean(np.where(valid,av,np.nan),axis=(1,2));dv=np.nanmean(np.where(valid,dv,np.nan),axis=(1,2))
                r=dict(baseline_mean=float(aa),candidate_mean=float(dd),absolute_reduction=float(aa-dd),
                       absolute_ci95=np.quantile(av-dv,[.025,.975]).tolist(),paired_episodes=int(mask.sum()))
                if aa>1e-12 and np.all(av>1e-12):r.update(relative_reduction=float(1-dd/aa),relative_ci95=np.quantile(1-dv/av,[.025,.975]).tolist())
                metrics[key]=r
            aggregates.append(dict(sigma=sigma,baseline=b,candidate=c,metrics=metrics))
    write(out/f'{phase}_report.json',dict(summaries=summaries,comparisons=comparisons,aggregate_comparisons=aggregates,
          scope='Paired fixed-model episodes; equal task/plant mixture stratified bootstrap; tail metrics paired successful episodes only'))


def run(args):
    p=read(args.output/'protocol.json')
    assert all(digest(checkpoint(args.model_root,s))==p['model_sha256'][tag(s)] for s in p['sigmas'])
    records=[]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        fs=[pool.submit(worker,args.model_root,args.output,args.prior,s,task,m,seed+i,args.phase)
            for s in p['sigmas'] for i,(task,m) in enumerate(p[f'{args.phase}_conditions']) for seed in p[f'{args.phase}_seed_blocks']]
        for f in as_completed(fs):
            r=f.result();records.append(r);print(f"{args.phase}: {len(records)}/{len(fs)} conditions/seeds completed",flush=True)
    summarize(args.output,args.phase,records)


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True)
    p.add_argument('--prior',type=Path,default=Path('results/tsmc_control_diagnose_20261201'))
    p.add_argument('--model-root',type=Path,default=Path('results/tsmc_control_sweep_20261201'))
    p.add_argument('--phase',choices=['freeze','covariance','residual'],required=True);p.add_argument('--workers',type=int,default=8)
    args=p.parse_args()
    if args.phase=='freeze':freeze(args)
    else:run(args)


if __name__=='__main__':main()
