"""Window residual forecast accuracy and paired closed-loop experiment.

Frozen representation and control settings. Validation truth is simulator-based
hyperparameter supervision, explicitly disclosed; it is never an online input.
Fresh test seeds are opened only after every selection has been saved.
"""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
import argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
import itertools
import json
from pathlib import Path
import shutil
import numpy as np
import torch
from tsmc_lite_validate import Lite,ROOT,checkpoint,conditions,scenarios,simulate_batch,read,write,tag,average,digest
from tsmc_residual_window import BatchResidualFilter

OUT=Path('results/tsmc_window_study_20261202')
PRIOR=Path('results/tsmc_lite_validation_20261202')
SOURCES=['tsmc_window_study.py','tsmc_residual_window.py','test_tsmc_residual_window.py',
         'tsmc_residual_filter_lite.py','tsmc_lite_validate.py','tsmc_control_diagnose.py',
         'tsmc_control_validate.py','tsmc_moments.py']


def candidates():
    specs=[dict(family='off',mode='off')]
    specs += [dict(family='fixed',mode='fixed',alpha=a) for a in (.002,.02,.1)]
    specs += [dict(family='legacy',mode='kalman',prior_scale=1.,drift_ratio=q) for q in (0.,1e-6,1e-4,1e-2)]
    specs += [dict(family='shrink',mode='kalman',prior_scale=k,drift_ratio=q)
              for k in (1e-4,1e-3,1e-2) for q in (0.,1e-6,1e-4)]
    specs += [dict(family='window_level',mode='window_level',window=w,prior_scale=k)
              for w in (5,15,40) for k in (1e-4,1e-3,1e-2,1.)]
    specs += [dict(family='window_trend',mode='window_trend',window=w,prior_scale=k,damping=b)
              for w in (5,15,40) for k in (1e-4,1e-3,1e-2,1.) for b in (.25,.5,1.)]
    for i,s in enumerate(specs):s['id']=f'candidate_{i:03d}'
    return specs


def build(training,n,spec):
    return BatchResidualFilter(training,n,**{k:v for k,v in spec.items() if k not in ('id','family')})


class WindowController(Lite):
    def __init__(self,path,config,spec):
        super().__init__(path,config,'off',0.);self.spec=spec
    def reset(self,n):
        super().reset(n);self.filter=build(self.constant,n,self.spec)
        self.predictions=[];self.estimates=[]
    def action(self,x,zr,zn):
        u,p,s=super().action(x,zr,zn)
        self.estimates.append(self.rhat.copy());self.predictions.append(p.copy())
        return u,p,s
    def update(self,x,p):
        self.rhat=self.filter.update(self.lift(x)-p,self.noise)


def initialize(out):
    out.mkdir(parents=True,exist_ok=False);(out/'source').mkdir();(out/'cache').mkdir()
    for name in SOURCES:shutil.copy2(Path(__file__).parent/name,out/'source'/name)
    config={tag(s):read(PRIOR/f'selection_{tag(s)}.json')['config'] for s in (.02,.04)}
    protocol=dict(sigmas=[.02,.04],steps=400,dt=.02,conditions=conditions(),configs=config,
        validation_seeds=[4100001,4110001],validation_n=8,
        estimation_test_seeds=[4200001,4210001,4220001],estimation_test_n=16,
        control_test_seeds=[4300001,4310001,4320001],control_test_n=16,
        candidates=candidates(),source_hashes={f:digest(out/'source'/f) for f in SOURCES},
        checkpoint_hashes={tag(s):digest(checkpoint(ROOT,s)) for s in (.02,.04)},
        selection='Per sigma and family: minimum mean per-episode lifted causal residual MSE on validation. Simulator conditional-mean truth supervises this hyperparameter selection, never online filtering. Lock both sigmas before any test.',
        target='E[lift(x_next)|x,applied_u]-original nominal prediction; 8x8 Legendre uniform-noise quadrature; physical mean checked analytically and first step against 12x12 quadrature.',
        window_model='Local linear mean within a finite window. Zero-mean level prior kappa*D; slope prior kappa*D/W^2 at latest observation. Full covariance measurement conditioning. Forecast level + beta*slope. beta>0 selected for trend; matched beta=0 separately tested.',
        window_scope='Rebuild posterior from rolling window information; do not treat overlapping windows as fresh independent observations. No process drift within local line; exact covariance only under this working local model.',
        controls='Identical existing base R/H/Q and feedback law; covariance control weight zero; only causal residual input changes. Saturated applied input used in prediction and covariance.',
        failures='Keep every observed transition, including terminal failure; mask unavailable future. Control failure penalties retained; tail metrics exclude unsuccessful pairs.',
        inference='Paired bootstrap stratified by task/mismatch, fixed trained models; no cross-training-seed claim.')
    write(out/'protocol.json',protocol)
    return protocol


def oracle(ctrl,x,u,pred,sigma,mismatch,order=8):
    nodes,w=np.polynomial.legendre.leggauss(order)
    nodes=np.array(list(itertools.product(nodes,repeat=2)));w=np.outer(w,w).ravel()/4
    mu=x+.02*np.stack((x[:,1],-(9.8+1.96*mismatch)*np.sin(x[:,0])-(1-.3*mismatch)*x[:,1]+np.cos(x[:,0])*u),-1)
    y=mu[:,None]+nodes[None]*np.sqrt(3)*sigma*ctrl.scalar.scale
    lifted=ctrl.lift(y.reshape(-1,2)).reshape(len(x),len(w),-1)
    truth=np.einsum('bph,p->bh',lifted,w)-pred
    np.testing.assert_allclose(truth[:,:2],mu/ctrl.scalar.scale-pred[:,:2],atol=2e-12)
    return truth


def make_cache(out,sigma,phase):
    torch.set_num_threads(1);p=read(out/'protocol.json');config=p['configs'][tag(sigma)]
    seeds=p['validation_seeds'] if phase=='validation' else p['estimation_test_seeds']
    n=p['validation_n'] if phase=='validation' else p['estimation_test_n']
    ctrl=Lite(checkpoint(ROOT,sigma),config,'off',0.);entries=[]
    np.save(out/f'training_covariance_{tag(sigma)}.npy',ctrl.constant)
    for seed in seeds:
        for i,(task,m) in enumerate(conditions()):
            scene=scenarios(seed+i,n,p['steps'],sigma,task,m)
            rows,arr=simulate_batch(ctrl,scene)
            ds=[];truths=[];rs=[];valids=[];quad_error=0.
            for k in range(p['steps']):
                valid=k<arr['counts'];x=np.nan_to_num(arr['states'][:,k]);nxt=np.nan_to_num(arr['states'][:,k+1]);u=np.nan_to_num(arr['controls'][:,k])
                z=ctrl.lift(x);pred=z@ctrl.A.T+(ctrl.B0+z@ctrl.Bb.T)*(u/8)[:,None]
                truth=oracle(ctrl,x,u,pred,sigma,m)
                if k==0:
                    refined=oracle(ctrl,x,u,pred,sigma,m,12)
                    quad_error=float(np.max(abs(truth-refined)))
                    np.testing.assert_allclose(truth,refined,atol=1e-9,rtol=1e-7)
                ds.append(ctrl.lift(nxt)-pred);truths.append(truth)
                rs.append(ctrl.cov(z,(u/8)[:,None]));valids.append(valid)
            name=f'{phase}_{tag(sigma)}_{seed+i}_{task}_m{int(m)}.npz'
            np.savez_compressed(out/'cache'/name,d=np.array(ds),truth=np.array(truths),noise=np.array(rs),valid=np.array(valids),
                                states=arr['states'],controls=arr['controls'],counts=arr['counts'])
            entries.append(dict(file=name,seed=seed+i,task=task,mismatch=m,failures=sum(r['failed'] for r in rows),quad_max_error=quad_error))
    write(out/f'cache_{phase}_{tag(sigma)}.json',entries)
    print('cache complete',sigma,phase,flush=True)


def score(out,sigma,phase,spec,save=False):
    torch.set_num_threads(1);training=np.load(out/f'training_covariance_{tag(sigma)}.npy')
    rows=[]
    for entry in read(out/f'cache_{phase}_{tag(sigma)}.json'):
        with np.load(out/'cache'/entry['file']) as data:
            d,truth,noise,valid=[data[k] for k in ('d','truth','noise','valid')]
        steps,n,h=d.shape;f=build(training,n,spec)
        errors=np.zeros((steps,n));physical=errors.copy();tail=errors.copy();power=errors.copy();predictions=[]
        for k in range(steps):
            estimate=f.mean.copy();error=(estimate-truth[k])**2
            errors[k]=error.mean(-1);physical[k]=error[:,:2].mean(-1);power[k]=(truth[k]**2).mean(-1)
            if save:predictions.append(estimate)
            f.update(d[k],noise[k])
            if k in (0,steps-1):np.linalg.cholesky(f.covariance)
        for j in range(n):
            v=valid[:,j];vt=v & (np.arange(steps)>=steps//2)
            rows.append(dict(seed=entry['seed'],task=entry['task'],mismatch=entry['mismatch'],trial=j,steps=int(v.sum()),
                mse=float(errors[v,j].mean()),physical_mse=float(physical[v,j].mean()),power=float(power[v,j].mean()),
                tail_mse=float(errors[vt,j].mean()) if vt.any() else None,
                tail_power=float(power[vt,j].mean()) if vt.any() else None))
        if save:
            folder=out/'traces';folder.mkdir(exist_ok=True)
            np.savez_compressed(folder/f'{spec["family"]}_{entry["file"]}',estimate=np.array(predictions))
    result=dict(sigma=sigma,spec=spec,mse=float(np.mean([r['mse'] for r in rows])),rows=rows)
    if phase=='validation':
        folder=out/'validation';folder.mkdir(exist_ok=True);write(folder/f'{tag(sigma)}_{spec["id"]}.json',result)
    return result


def select(out,workers):
    p=read(out/'protocol.json')
    if (out/'selection.json').exists():raise ValueError('Selection already locked')
    jobs=[(s,spec) for s in p['sigmas'] for spec in p['candidates']];records={s:[] for s in p['sigmas']}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures=[pool.submit(score,out,s,'validation',spec) for s,spec in jobs]
        for i,f in enumerate(as_completed(futures)):
            r=f.result();records[r['sigma']].append(r)
            if (i+1)%10==0 or i+1==len(futures):print('validation',i+1,'/',len(futures),flush=True)
    chosen={}
    for sigma,recs in records.items():
        families=sorted(set(r['spec']['family'] for r in recs));chosen[tag(sigma)]={}
        for family in families:
            best=min((r for r in recs if r['spec']['family']==family),key=lambda r:(r['mse'],r['spec']['id']))
            chosen[tag(sigma)][family]=best['spec']
        matched=dict(chosen[tag(sigma)]['window_trend'],family='trend_no_extrap',damping=0.,id='matched_no_extrap')
        chosen[tag(sigma)]['trend_no_extrap']=matched
        print('selected',sigma,chosen[tag(sigma)],flush=True)
    write(out/'selection.json',chosen)


def paired(base,candidate,key):
    def identity(r):return (r['task'],r['mismatch'],r['seed'],r['trial'])
    base=sorted(base,key=identity);candidate=sorted(candidate,key=identity)
    assert [identity(r) for r in base]==[identity(r) for r in candidate]
    rng=np.random.default_rng(4400001);boot_b=[];boot_c=[];all_b=[];all_c=[];n=0
    for task,m in conditions():
        pairs=[(b[key],c[key]) for b,c in zip(base,candidate) if b['task']==task and b['mismatch']==m and b[key] is not None and c[key] is not None]
        if not pairs:continue
        b,c=np.array(pairs).T;ids=rng.integers(0,len(b),(4000,len(b)))
        boot_b.append(b[ids].mean(1));boot_c.append(c[ids].mean(1));all_b.append(b.mean());all_c.append(c.mean());n+=len(b)
    if not n:return None
    bb=np.mean(boot_b,axis=0);cc=np.mean(boot_c,axis=0);mb=float(np.mean(all_b));mc=float(np.mean(all_c))
    r=dict(absolute_reduction=mb-mc,absolute_ci95=np.quantile(bb-cc,[.025,.975]).tolist(),paired_episodes=n)
    if mb>1e-15 and np.all(bb>1e-15):r.update(relative_reduction=1-mc/mb,relative_ci95=np.quantile(1-cc/bb,[.025,.975]).tolist())
    return r


def control_job(out,sigma,spec,seed,task,m):
    torch.set_num_threads(1);p=read(out/'protocol.json');config=p['configs'][tag(sigma)]
    ctrl=WindowController(checkpoint(ROOT,sigma),config,spec)
    scene=scenarios(seed,p['control_test_n'],p['steps'],sigma,task,m)
    rows,arr=simulate_batch(ctrl,scene)
    estimates=np.array(ctrl.estimates);predictions=np.array(ctrl.predictions)
    for j,row in enumerate(rows):
        count=row['completed_steps'];x=arr['states'][j,:count];u=arr['controls'][j,:count]
        mu=x+.02*np.stack((x[:,1],-(9.8+1.96*m)*np.sin(x[:,0])-(1-.3*m)*x[:,1]+np.cos(x[:,0])*u),-1)
        np.testing.assert_allclose(arr['states'][j,1:count+1]-mu,scene['noise'][j,:count],atol=2e-12,rtol=1e-10)
        assert np.max(abs(u),initial=0)<=8.
        truth=mu/ctrl.scalar.scale-predictions[:count,j,:2]
        row.update(seed=seed,task=task,mismatch=m,residual_physical_mse=float(np.mean((truth-estimates[:count,j,:2])**2)))
        assert abs(row['cost']-row['tracking_cost']-row['input_cost']-row['failure_penalty'])<1e-12
    folder=out/'control';folder.mkdir(exist_ok=True)
    name=f'{tag(sigma)}_{spec["family"]}_{seed}_{task}_m{int(m)}'
    write(folder/f'{name}.json',dict(spec=spec,trials=rows))
    np.savez_compressed(folder/f'{name}.npz',**arr,estimates=estimates,predictions=predictions)
    return dict(sigma=sigma,family=spec['family'],rows=rows)


def test(out,workers):
    p=read(out/'protocol.json');chosen=read(out/'selection.json');all_accuracy={};all_control={}
    for sigma in p['sigmas']:
        assert digest(checkpoint(ROOT,sigma))==p['checkpoint_hashes'][tag(sigma)]
        make_cache(out,sigma,'test');all_accuracy[sigma]={};all_control[sigma]={}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures=[pool.submit(score,out,s,'test',spec,True) for s in p['sigmas'] for spec in chosen[tag(s)].values()]
        for f in as_completed(futures):
            r=f.result();all_accuracy[r['sigma']][r['spec']['family']]=r['rows']
    for sigma in p['sigmas']:write(out/f'accuracy_{tag(sigma)}.json',all_accuracy[sigma])
    jobs=[(s,spec,seed+i,task,m) for s in p['sigmas'] for spec in chosen[tag(s)].values()
          for seed in p['control_test_seeds'] for i,(task,m) in enumerate(conditions())]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        fs=[pool.submit(control_job,out,*args) for args in jobs]
        for i,f in enumerate(as_completed(fs)):
            r=f.result();all_control[r['sigma']].setdefault(r['family'],[]).extend(r['rows'])
            if (i+1)%12==0 or i+1==len(fs):print('control',i+1,'/',len(fs),flush=True)
    summaries=[];comparisons=[]
    for sigma in p['sigmas']:
        write(out/f'control_{tag(sigma)}.json',all_control[sigma])
        for family in chosen[tag(sigma)]:
            a=all_accuracy[sigma][family];c=all_control[sigma][family];mse=float(np.mean([r['mse'] for r in a]));power=float(np.mean([r['power'] for r in a]))
            summaries.append(dict(sigma=sigma,family=family,spec=chosen[tag(sigma)][family],episodes=len(a),mse=mse,nmse=mse/power,
                physical_mse=float(np.mean([r['physical_mse'] for r in a])),control=average(c),
                control_residual_physical_mse=float(np.mean([r['residual_physical_mse'] for r in c]))))
        for b in chosen[tag(sigma)]:
            if b=='window_trend':continue
            comparisons.append(dict(sigma=sigma,baseline=b,candidate='window_trend',
                accuracy={k:paired(all_accuracy[sigma][b],all_accuracy[sigma]['window_trend'],k) for k in ('mse','physical_mse','tail_mse')},
                control={k:paired(all_control[sigma][b],all_control[sigma]['window_trend'],k) for k in ('cost','failed','energy','tail_angle_rmse','residual_physical_mse')}))
    write(out/'report.json',dict(summaries=summaries,comparisons=comparisons))
    print('COMPLETE',flush=True)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,default=OUT)
    parser.add_argument('--workers',type=int,default=4);parser.add_argument('--phase',choices=['all','prepare','select','test'],default='all')
    args=parser.parse_args();torch.set_num_threads(1)
    if args.phase in ('all','prepare'):
        p=initialize(args.output)
        for sigma in p['sigmas']:make_cache(args.output,sigma,'validation')
    if args.phase in ('all','select'):select(args.output,args.workers)
    if args.phase in ('all','test'):test(args.output,args.workers)


if __name__=='__main__':main()
