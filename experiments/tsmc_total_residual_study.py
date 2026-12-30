"""Causal TOTAL lifted-residual distribution and paired closed-loop study.

Hyperparameters use observed-residual Gaussian scores on new validation data.
Simulator moments are restricted to held-out diagnostics. Both first and second
moments enter an explicitly declared local expected-cost control surrogate.
"""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
import argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
import itertools
from pathlib import Path
import shutil
import time
import numpy as np
import torch
from tsmc_control_diagnose import (BatchController,checkpoint,conditions,scenarios,simulate_batch,
                                  read,write,tag,average,digest)
from tsmc_window_study import paired
from tsmc_total_residual import TotalResidualWindow,gaussian_metrics

ROOT=Path('results/tsmc_control_sweep_20261201')
PRIOR=Path('results/tsmc_lite_validation_20261202')
OUT=Path('results/tsmc_total_residual_distribution_20261202')
SOURCES=['tsmc_total_residual.py','tsmc_total_residual_study.py','test_tsmc_total_residual.py',
         'test_tsmc_total_residual_control.py','tsmc_window_study.py','tsmc_residual_window.py',
         'tsmc_residual_filter_lite.py','tsmc_lite_validate.py','tsmc_control_diagnose.py',
         'tsmc_control_validate.py','tsmc_moments.py']


def candidates():
    specs=[dict(family='head',mode='head'),dict(family='static',mode='static')]
    specs += [dict(family='mean',mode='mean',window=w,kappa=k) for w in (5,20,80) for k in (10.,100.,1000.)]
    specs += [dict(family='cov',mode='cov',window=w,nu=v) for w in (5,20,80) for v in (10.,100.,1000.)]
    specs += [dict(family='joint',mode='joint',window=w,kappa=k,nu=v)
              for w in (5,20,80) for k in (10.,100.,1000.) for v in (10.,100.,1000.)]
    for i,s in enumerate(specs):s['id']=f'candidate_{i:03d}'
    return specs


def build(n,h,spec,static=None):
    return TotalResidualWindow(n,h,static=static,**{k:v for k,v in spec.items() if k in ('mode','window','kappa','nu')})


class DistributionController(BatchController):
    def __init__(self,path,config,spec=None,static=None,behavior='distribution'):
        super().__init__(path,dict(config,uncertainty=0.,alpha=0.))
        self.spec=spec or dict(mode='head');self.static_moments=static;self.behavior=behavior

    def cov(self,z,u):
        c=self.scalar;raw=np.tanh(np.concatenate((z,u[...,None]),-1)@c.W1.T+c.b1)@c.W2.T+c.b2
        split=c.model.h*c.model.rank
        f=raw[...,:split].reshape(*raw.shape[:-1],c.model.h,c.model.rank)*c.cs[:,None]
        diagonal=(np.logaddexp(0,raw[...,split:])+1e-8)*c.cs**2+c.model.cov_floor
        return f@f.swapaxes(-1,-2)+diagonal[...,None,:]*np.eye(c.model.h)

    def reset(self,n):
        super().reset(n);self.filter=build(n,len(self.A),self.spec,self.static_moments)
        self.means=[];self.covariances=[];self.observed=[];self.nominals=[];self.latencies=[]

    def decision_terms(self,z,zr,zn):
        B=self.B0+z@self.Bb.T;P=np.broadcast_to(self.Pf,(len(z),*self.Pf.shape)).copy()
        for _ in range(self.config['horizon']-1):
            PA=P@self.A;PB=(P@B[...,None])[...,0];v=PB@self.A
            P=self.Q+self.A.T@PA-v[:,:,None]*v[:,None,:]/(self.R+np.sum(B*PB,axis=1))[:,None,None]
            P=.5*(P+P.swapaxes(-1,-2))
        PB=(P@B[...,None])[...,0];denom=self.R+np.sum(B*PB,axis=1)
        ff=np.sum(B*(zn-zr@self.A.T),axis=1)/np.maximum(np.sum(B**2,axis=1),1e-30)
        error=(z-zr)@self.A.T
        nominal=ff-np.sum(PB*error,axis=1)/denom
        return B,P,ff,error,nominal

    def objective(self,z,B,P,ff,error,xi):
        zz=np.broadcast_to(z[:,None,:],(*xi.shape,z.shape[-1]));r=self.cov(zz,xi)
        m,s=self.filter.predict(r)
        if self.behavior=='joint_mean_only':s=r
        if self.behavior=='joint_cov_only':m=np.zeros_like(m)
        e=error[:,None,:]+B[:,None,:]*(xi-ff[:,None])[...,None]+m
        score=self.R*(xi-ff[:,None])**2+np.einsum('nci,nij,ncj->nc',e,P,e)
        if self.behavior!='joint_no_risk':score+=np.einsum('nij,ncji->nc',P,s)
        return score

    def optimize(self,z,B,P,ff,error,nominal):
        n=len(z);xi=np.concatenate((np.broadcast_to(np.linspace(-1,1,17),(n,17)),np.clip(nominal,-1,1)[:,None]),1)
        def choose(candidates):
            values=self.objective(z,B,P,ff,error,candidates);ids=values.argmin(1)
            return candidates[np.arange(n),ids],values[np.arange(n),ids]
        best,value=choose(xi);step=.125
        for _ in range(6):
            best,value=choose(np.clip(best[:,None]+np.linspace(-step,step,9),-1,1));step/=4
        # Parabolic interpolation resolves very small covariance-induced actions.
        mid=np.clip(best,-1+step,1-step)
        points=mid[:,None]+np.array([-step,0.,step]);v=self.objective(z,B,P,ff,error,points)
        curvature=v[:,0]-2*v[:,1]+v[:,2]
        offset=np.zeros(n);good=curvature>1e-14
        offset[good]=.5*step*(v[good,0]-v[good,2])/curvature[good]
        proposal=np.clip(mid+np.clip(offset,-step,step),-1,1)
        return choose(np.stack((best,proposal,np.clip(nominal,-1,1)),1))[0]

    def action(self,x,zr,zn):
        start=time.perf_counter();z=self.lift(x)
        if self.behavior=='original':
            u,p,sat=super().action(x,zr,zn)
        else:
            B,P,ff,error,nominal=self.decision_terms(z,zr,zn)
            xi=self.optimize(z,B,P,ff,error,nominal);u=8*xi
            p=z@self.A.T+B*xi[:,None];sat=abs(xi)>=1-1e-10
        self.saved_r=self.cov(z,u/8);m,s=self.filter.predict(self.saved_r)
        if self.behavior=='joint_mean_only':s=self.saved_r
        if self.behavior=='joint_cov_only':m=np.zeros_like(m)
        self.means.append(m);self.covariances.append(s);self.nominals.append(p.copy())
        self.latencies.append(time.perf_counter()-start)
        return u,p,sat

    def update(self,x,p):
        d=self.lift(x)-p;self.observed.append(d.copy());self.filter.update(d,self.saved_r)


def initialize(out):
    out.mkdir(parents=True,exist_ok=False);(out/'source').mkdir();(out/'cache').mkdir()
    for name in SOURCES:shutil.copy2(Path(__file__).parent/name,out/'source'/name)
    config={tag(s):read(PRIOR/f'selection_{tag(s)}.json')['config'] for s in (.02,.04)}
    p=dict(sigmas=[.02,.04],steps=400,dt=.02,conditions=conditions(),configs=config,
        fit_seeds=[5100001],fit_n=8,validation_seeds=[5200001,5210001],validation_n=8,
        test_seeds=[5300001,5310001,5320001],test_n=16,
        control_seeds=[5500001,5510001,5520001],control_n=16,candidates=candidates(),
        source_hashes={f:digest(out/'source'/f) for f in SOURCES},
        checkpoint_hashes={tag(s):digest(checkpoint(ROOT,s)) for s in (.02,.04)},
        selection='Minimum mean per-episode Gaussian NLL of observed TOTAL residual, separately by sigma and family. No oracle labels in calibration or selection. Both selections locked before tests.',
        target='e[k+1]=lift(x[k+1])-original M(z[k],actual applied u[k]); forecast before observing x[k+1]',
        statistics='Whiten each completed residual with saved original head Cholesky. Regularized local first/second moments; map with current candidate head. Gaussian moment approximation, not a claim of Gaussian noise.',
        static='Independent fit split; pooled standardized first/second moments; kappa=nu=100 prior pseudo-counts; same current-head mapping.',
        oracle='TEST ONLY 8x8 Legendre quadrature, first transition also 12x12; physical moments checked analytically.',
        controller='Fixed original Q/R/H; freeze current B for Riccati P. Minimize R*(xi-ff)^2 + (A*(z-zref)+B*(xi-ff)+m)^T P*(...)+tr(P*S), xi in [-1,1]. This is a local expected-cost-to-go surrogate, NOT full stochastic MPC. Weight of covariance is 1, no test tuning.',
        optimizer='Global 17-point grid including original action; six 9-point local refinements; local parabolic interpolation; retain original action as candidate.',
        comparisons='Original controller, head, static, selected mean, selected cov, joint; matched joint mean-only/cov-only/no-risk ablations use joint hyperparameters.',
        failures='Keep terminal failed transitions, mask subsequent unavailable data; control missing-step penalty 100. Tail metrics successful episodes only.',
        inference='4000 paired episode bootstrap replicates stratified by task/mismatch. Fixed trained representation, no training-seed generalization claim.')
    write(out/'protocol.json',p);return p


def oracle(ctrl,x,u,pred,sigma,mismatch,order=8):
    nodes,w=np.polynomial.legendre.leggauss(order);nodes=np.array(list(itertools.product(nodes,repeat=2)));w=np.outer(w,w).ravel()/4
    mu=x+.02*np.stack((x[:,1],-(9.8+1.96*mismatch)*np.sin(x[:,0])-(1-.3*mismatch)*x[:,1]+np.cos(x[:,0])*u),-1)
    y=mu[:,None]+nodes[None]*np.sqrt(3)*sigma*ctrl.scalar.scale
    lifted=ctrl.lift(y.reshape(-1,2)).reshape(len(x),len(w),-1)
    mean=np.einsum('bph,p->bh',lifted,w);center=lifted-mean[:,None,:]
    cov=np.einsum('bpi,bpj,p->bij',center,center,w)
    np.testing.assert_allclose((mean-pred)[:,:2],mu/ctrl.scalar.scale-pred[:,:2],atol=2e-12)
    np.testing.assert_allclose(cov[:,:2,:2],np.broadcast_to(sigma**2*np.eye(2),(len(x),2,2)),atol=2e-12)
    return mean-pred,cov


def make_cache(out,sigma,phase):
    torch.set_num_threads(1);p=read(out/'protocol.json');n=p[phase+'_n'];entries=[]
    ctrl=DistributionController(checkpoint(ROOT,sigma),p['configs'][tag(sigma)],behavior='original')
    for seed in p[phase+'_seeds']:
        for i,(task,mismatch) in enumerate(conditions()):
            scene=scenarios(seed+i,n,p['steps'],sigma,task,mismatch);rows,arr=simulate_batch(ctrl,scene)
            ds=[];rs=[];valids=[];means=[];covs=[];quad_error=0.
            for k in range(p['steps']):
                valid=k<arr['counts'];x=np.nan_to_num(arr['states'][:,k]);nxt=np.nan_to_num(arr['states'][:,k+1]);u=np.nan_to_num(arr['controls'][:,k])
                z=ctrl.lift(x);pred=z@ctrl.A.T+(ctrl.B0+z@ctrl.Bb.T)*(u/8)[:,None]
                ds.append(ctrl.lift(nxt)-pred);rs.append(ctrl.cov(z,u/8));valids.append(valid)
                if phase=='test':
                    mean,cov=oracle(ctrl,x,u,pred,sigma,mismatch);means.append(mean);covs.append(cov)
                    if k==0:
                        mm,cc=oracle(ctrl,x,u,pred,sigma,mismatch,12)
                        quad_error=max(float(np.max(abs(mean-mm))),float(np.max(abs(cov-cc))))
                        np.testing.assert_allclose(mean,mm,atol=1e-9,rtol=1e-7);np.testing.assert_allclose(cov,cc,atol=1e-9,rtol=1e-7)
            name=f'{phase}_{tag(sigma)}_{seed+i}_{task}_m{int(mismatch)}.npz'
            arrays=dict(d=np.array(ds),head=np.array(rs),valid=np.array(valids),**arr)
            if phase=='test':arrays.update(truthmean=np.array(means),truthcov=np.array(covs))
            np.savez_compressed(out/'cache'/name,**arrays)
            entries.append(dict(file=name,seed=seed+i,task=task,mismatch=mismatch,failures=sum(r['failed'] for r in rows),quad_error=quad_error))
    write(out/f'cache_{phase}_{tag(sigma)}.json',entries)
    print('cache complete',sigma,phase,flush=True)


def fit_static(out,sigma):
    total=0;sum_y=None;sum_outer=None
    for entry in read(out/f'cache_fit_{tag(sigma)}.json'):
        with np.load(out/'cache'/entry['file']) as a:
            d=a['d'][a['valid']];r=a['head'][a['valid']]
        y=np.linalg.solve(np.linalg.cholesky(r),d[...,None])[...,0]
        if sum_y is None:sum_y=np.zeros(y.shape[-1]);sum_outer=np.zeros((y.shape[-1],y.shape[-1]))
        sum_y+=y.sum(0);sum_outer+=y.T@y;total+=len(y)
    k=total+100.;mean=sum_y/k;cov=(100*np.eye(len(mean))+sum_outer-np.outer(sum_y,sum_y)/k)/(100+total)*(1+1/k)
    np.savez(out/f'static_{tag(sigma)}.npz',mean=mean,cov=cov,count=total)


def load_static(out,sigma):
    with np.load(out/f'static_{tag(sigma)}.npz') as a:return a['mean'],a['cov']


def summarize(rows):
    excluded={'seed','task','mismatch','trial','steps'}
    return {k:float(np.mean([r[k] for r in rows if r[k] is not None]))
            if any(r[k] is not None for r in rows) else None for k in rows[0] if k not in excluded}


def episode_rows(metrics,valid,entry):
    result=[];steps,n=valid.shape
    for j in range(n):
        v=valid[:,j];tail=v & (np.arange(steps)>=steps//2)
        row=dict(seed=entry['seed'],task=entry['task'],mismatch=entry['mismatch'],trial=j,steps=int(v.sum()))
        row.update({k:float(a[v,j].mean()) for k,a in metrics.items()})
        for key in ('nll','crps','coverage90'):
            row['tail_'+key]=float(metrics[key][tail,j].mean()) if tail.any() else None
        result.append(row)
    return result


def score(out,sigma,phase,spec,save=False):
    torch.set_num_threads(1);rows=[];static=load_static(out,sigma)
    for entry in read(out/f'cache_{phase}_{tag(sigma)}.json'):
        with np.load(out/'cache'/entry['file']) as a:data={k:a[k] for k in a.files if k in ('d','head','valid','truthmean','truthcov')}
        d,r,valid=[data[k] for k in ('d','head','valid')];steps,n,h=d.shape;f=build(n,h,spec,static);means=[];covs=[]
        for k in range(steps):
            m,s=f.predict(r[k]);means.append(m);covs.append(s);f.update(d[k],r[k])
        means=np.array(means);covs=np.array(covs);metrics=gaussian_metrics(d,means,covs)
        if phase=='test':
            tm,tc=data['truthmean'],data['truthcov'];delta=means-tm
            metrics.update(mean_mse=(delta**2).mean(-1),mean_power=(tm**2).mean(-1),
                physical_mean_mse=(delta[...,:2]**2).mean(-1),
                covariance_mse=((covs-tc)**2).mean((-1,-2)),covariance_power=(tc**2).mean((-1,-2)))
            L=np.linalg.cholesky(covs);white=np.linalg.solve(L,delta[...,None])[...,0]
            inv=np.linalg.solve(covs,np.broadcast_to(np.eye(h),covs.shape))
            metrics['expected_nll']=.5*(np.sum(white**2,-1)+np.einsum('...ij,...ji->...',inv,tc)+2*np.log(np.diagonal(L,axis1=-2,axis2=-1)).sum(-1)+h*np.log(2*np.pi))
        rows.extend(episode_rows(metrics,valid,entry))
        if save and spec['family'] in ('head','static','joint'):
            folder=out/'traces';folder.mkdir(exist_ok=True)
            np.savez_compressed(folder/f'{spec["family"]}_{entry["file"]}',mean=means,covariance=covs)
    result=dict(sigma=sigma,spec=spec,summary=summarize(rows),rows=rows)
    if phase=='validation':
        folder=out/'validation';folder.mkdir(exist_ok=True);write(folder/f'{tag(sigma)}_{spec["id"]}.json',result)
    return result


def select(out,workers):
    p=read(out/'protocol.json')
    if (out/'selection.json').exists():raise ValueError('Selection already locked')
    jobs=[(s,spec) for s in p['sigmas'] for spec in p['candidates']];records={s:[] for s in p['sigmas']}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        fs=[pool.submit(score,out,s,'validation',spec) for s,spec in jobs]
        for i,f in enumerate(as_completed(fs)):
            r=f.result();records[r['sigma']].append(r)
            if (i+1)%10==0 or i+1==len(fs):print('validation',i+1,'/',len(fs),flush=True)
    chosen={}
    for sigma,recs in records.items():
        chosen[tag(sigma)]={}
        for family in ('head','static','mean','cov','joint'):
            best=min((r for r in recs if r['spec']['family']==family),key=lambda r:(r['summary']['nll'],r['spec']['id']))
            chosen[tag(sigma)][family]=best['spec']
        print('selected',sigma,chosen[tag(sigma)],flush=True)
    write(out/'selection.json',chosen)


def control_methods(chosen):
    methods={k:dict(spec=v,behavior='distribution') for k,v in chosen.items()}
    methods['original']=dict(spec=chosen['head'],behavior='original')
    for k in ('joint_mean_only','joint_cov_only','joint_no_risk'):
        methods[k]=dict(spec=chosen['joint'],behavior=k)
    return methods


def control_job(out,sigma,method,choice,seed,task,mismatch):
    torch.set_num_threads(1);p=read(out/'protocol.json');static=load_static(out,sigma)
    ctrl=DistributionController(checkpoint(ROOT,sigma),p['configs'][tag(sigma)],static=static,**choice)
    scene=scenarios(seed,p['control_n'],p['steps'],sigma,task,mismatch);rows,arr=simulate_batch(ctrl,scene)
    means,covs,d=[np.array(x) for x in (ctrl.means,ctrl.covariances,ctrl.observed)]
    scores=gaussian_metrics(d,means,covs)
    for j,row in enumerate(rows):
        count=row['completed_steps'];x=arr['states'][j,:count];u=arr['controls'][j,:count]
        mu=x+.02*np.stack((x[:,1],-(9.8+1.96*mismatch)*np.sin(x[:,0])-(1-.3*mismatch)*x[:,1]+np.cos(x[:,0])*u),-1)
        np.testing.assert_allclose(arr['states'][j,1:count+1]-mu,scene['noise'][j,:count],atol=2e-12,rtol=1e-10)
        assert np.max(abs(u),initial=0)<=8.
        row.update(seed=seed,task=task,mismatch=mismatch)
        row.update({'residual_'+k:float(scores[k][:count,j].mean()) for k in ('nll','crps','coverage90')})
        assert abs(row['cost']-row['tracking_cost']-row['input_cost']-row['failure_penalty'])<1e-12
    folder=out/'control';folder.mkdir(exist_ok=True);name=f'{tag(sigma)}_{method}_{seed}_{task}_m{int(mismatch)}'
    write(folder/f'{name}.json',dict(choice=choice,trials=rows,batch_step_ms=1000*float(np.median(ctrl.latencies))))
    np.savez_compressed(folder/f'{name}.npz',**arr,means=means,covariances=covs,nominals=np.array(ctrl.nominals))
    return dict(sigma=sigma,method=method,rows=rows)


def aggregate(out):
    p=read(out/'protocol.json');chosen=read(out/'selection.json');summaries=[];comparisons=[];condition_summaries=[]
    for sigma in p['sigmas']:
        accuracy=read(out/f'accuracy_{tag(sigma)}.json');controls=read(out/f'control_{tag(sigma)}.json')
        for family,rows in accuracy.items():
            a=summarize(rows);a['mean_nmse']=a['mean_mse']/a['mean_power'];a['covariance_nmse']=a['covariance_mse']/a['covariance_power']
            summaries.append(dict(sigma=sigma,family=family,episodes=len(rows),accuracy=a))
            for task,m in conditions():
                sub=[r for r in rows if r['task']==task and r['mismatch']==m]
                condition_summaries.append(dict(sigma=sigma,family=family,task=task,mismatch=m,accuracy=summarize(sub)))
        for method,rows in controls.items():
            summary=average(rows);summary.update({k:float(np.mean([r[k] for r in rows])) for k in ('residual_nll','residual_crps','residual_coverage90')})
            summaries.append(dict(sigma=sigma,method=method,episodes=len(rows),control=summary))
            for task,m in conditions():
                condition_summaries.append(dict(sigma=sigma,method=method,task=task,mismatch=m,control=average([r for r in rows if r['task']==task and r['mismatch']==m])))
        for baseline in ('head','static','mean','cov','matched_mean','matched_cov'):
            comparisons.append(dict(sigma=sigma,baseline=baseline,candidate='joint',
                accuracy={k:paired(accuracy[baseline],accuracy['joint'],k) for k in ('nll','expected_nll','crps','mean_mse','covariance_mse')}))
        for baseline in controls:
            if baseline!='joint':comparisons.append(dict(sigma=sigma,baseline=baseline,candidate='joint',
                control={k:paired(controls[baseline],controls['joint'],k) for k in ('cost','failed','energy','tail_angle_rmse','input_increment_rms','residual_nll','residual_crps')}))
    write(out/'report.json',dict(summaries=summaries,comparisons=comparisons,conditions=condition_summaries))


def test(out,workers):
    p=read(out/'protocol.json');chosen=read(out/'selection.json');all_accuracy={};all_control={}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        fs=[]
        for sigma in p['sigmas']:
            assert digest(checkpoint(ROOT,sigma))==p['checkpoint_hashes'][tag(sigma)]
            fs.append(pool.submit(make_cache,out,sigma,'test'))
        for f in fs:f.result()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        fs=[]
        for s in p['sigmas']:
            specs=list(chosen[tag(s)].values());joint=chosen[tag(s)]['joint']
            specs += [dict(joint,family='matched_mean',mode='mean'),dict(joint,family='matched_cov',mode='cov')]
            all_accuracy[s]={};all_control[s]={}
            fs += [pool.submit(score,out,s,'test',spec,True) for spec in specs]
        for f in as_completed(fs):
            r=f.result();all_accuracy[r['sigma']][r['spec']['family']]=r['rows']
    for s in p['sigmas']:write(out/f'accuracy_{tag(s)}.json',all_accuracy[s])
    print('prediction test complete',flush=True)
    jobs=[(s,method,choice,seed+i,task,m) for s in p['sigmas'] for method,choice in control_methods(chosen[tag(s)]).items()
          for seed in p['control_seeds'] for i,(task,m) in enumerate(conditions())]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        fs=[pool.submit(control_job,out,*args) for args in jobs]
        for i,f in enumerate(as_completed(fs)):
            r=f.result();all_control[r['sigma']].setdefault(r['method'],[]).extend(r['rows'])
            if (i+1)%12==0 or i+1==len(fs):print('control',i+1,'/',len(fs),flush=True)
    for s in p['sigmas']:write(out/f'control_{tag(s)}.json',all_control[s])
    aggregate(out);print('COMPLETE',flush=True)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,default=OUT);parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--phase',choices=['all','prepare','select','test','aggregate'],default='all');args=parser.parse_args();torch.set_num_threads(1)
    if args.phase in ('all','prepare'):
        p=initialize(args.output)
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            fs=[pool.submit(make_cache,args.output,s,phase) for s in p['sigmas'] for phase in ('fit','validation')]
            for f in fs:f.result()
        for s in p['sigmas']:fit_static(args.output,s)
    if args.phase in ('all','select'):select(args.output,args.workers)
    if args.phase in ('all','test'):test(args.output,args.workers)
    if args.phase=='aggregate':aggregate(args.output)


if __name__=='__main__':main()
