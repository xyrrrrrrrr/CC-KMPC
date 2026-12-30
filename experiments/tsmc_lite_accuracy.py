"""Causal trajectory residual accuracy, then control with accuracy-selected filters."""
from tsmc_lite_validate import *
import itertools
OUT=Path('results/tsmc_lite_accuracy_20261202')
PRIOR=Path('results/tsmc_lite_validation_20261202')

def replay(sigma,config,seed,n,candidates,save=None):
    base=Lite(checkpoint(ROOT,sigma),config,'off',0.)
    nodes,w=np.polynomial.legendre.leggauss(8)
    nodes=np.array(list(itertools.product(nodes,repeat=2)));w=np.outer(w,w).ravel()/4
    totals={key:[] for key in candidates};traces={}
    for i,(task,m) in enumerate(conditions()):
        scene=scenarios(seed+i,n,400,sigma,task,m)
        rows,arr=simulate_batch(base,scene)
        # Score every observed transition, including the terminal failure transition.
        filters={key:Lite(checkpoint(ROOT,sigma),config,*value) for key,value in candidates.items()}
        for f in filters.values(): f.reset(n)
        errors={key:[] for key in candidates};truths=[];estimates={key:[] for key in candidates};observations=[]
        for k in range(400):
            valid=k<arr['counts']; x=np.nan_to_num(arr['states'][:,k]);nxt=np.nan_to_num(arr['states'][:,k+1]);u=np.nan_to_num(arr['controls'][:,k])
            z=base.lift(x);pred=z@base.A.T+(base.B0+z@base.Bb.T)*(u/8)[:,None]
            mu=x+.02*np.stack((x[:,1],-(9.8+1.96*m)*np.sin(x[:,0])-(1-.3*m)*x[:,1]+np.cos(x[:,0])*u),-1)
            y=mu[:,None]+nodes[None]*np.sqrt(3)*sigma*base.scalar.scale
            truth=np.einsum('bph,p->bh',base.lift(y.reshape(-1,2)).reshape(n,len(w),-1),w)-pred
            np.testing.assert_allclose(truth[:,:2],mu/base.scalar.scale-pred[:,:2],atol=1e-12)
            noise=base.cov(z,(u/8)[:,None]);truths.append(np.where(valid[:,None],truth,np.nan));observations.append(base.lift(nxt)-pred)
            for key,f in filters.items():
                estimates[key].append(f.rhat.copy())
                errors[key].append(np.where(valid[:,None],(f.rhat-truth)**2,np.nan))  # Before seeing next state.
                f.noise=noise;f.update(nxt,pred)
        truth=np.array(truths)
        for key in candidates:
            e=np.array(errors[key]);total=np.nanmean(e,axis=(0,2));physical=np.nanmean(e[:,:,:2],axis=(0,2))
            for j in range(n):totals[key].append(dict(task=task,mismatch=m,trial=j,mse=float(total[j]),physical_mse=float(physical[j]),truth_power=float(np.nanmean(truth[:,j]**2)),observed_steps=int(arr['counts'][j])))
        if save:
            traces[f'{task}_{int(m)}_truth']=truth;traces[f'{task}_{int(m)}_observed']=np.array(observations)
            for key in candidates:traces[f'{task}_{int(m)}_{key}']=np.array(estimates[key])
    if save:np.savez_compressed(save,**traces)
    return totals

def main():
    torch.set_num_threads(1);OUT.mkdir(exist_ok=False)
    write(OUT/'protocol.json',dict(validation_seed=3100001,test_seed=3200001,control_test_seed=3300001,
        validation_n=8,test_n=32,steps=400,conditions=conditions(),
        target='E[lift(x_next)|x,applied_u]-nominal; 8x8 Gauss Legendre uniform noise quadrature',
        timing='Estimate BEFORE observing next state; same off-controller trajectories for all estimators',
        selection='Mean lifted-coordinate residual MSE on validation only. Oracle is evaluation only.',
        source_hash=digest(__file__)))
    report=[]
    for sigma in (.02,.04):
        old=read(PRIOR/f'selection_{tag(sigma)}.json');config=old['config']
        candidates={'off':('off',0.)}
        for mode in ('fixed','constant','diagonal','full'):
            for param in ([.002,.02,.1,.5] if mode=='fixed' else [0.,1e-6,1e-4,1e-2]):candidates[f'{mode}_{param}']=(mode,param)
        val=replay(sigma,config,3100001,8,candidates)
        chosen={'off':('off',0.)}
        for mode in ('fixed','constant','diagonal','full'):
            key=min([k for k in candidates if k.startswith(mode+'_')],key=lambda k:np.mean([r['mse'] for r in val[k]]));chosen[mode]=candidates[key]
        write(OUT/f'selection_{tag(sigma)}.json',dict(chosen=chosen,validation=val))
        print('selected',sigma,chosen,flush=True)
        tested=replay(sigma,config,3200001,32,chosen,OUT/f'traces_{tag(sigma)}.npz')
        write(OUT/f'accuracy_{tag(sigma)}.json',tested)
        controls={}
        for mode,(method,param) in chosen.items():
            controls[mode]=run(sigma,config,method,param,3300001,32)
            mse=np.mean([r['mse'] for r in tested[mode]]);power=np.mean([r['truth_power'] for r in tested[mode]])
            report.append(dict(sigma=sigma,method=mode,param=param,residual_mse=float(mse),residual_nmse=float(mse/power),control=average(controls[mode])))
            print('test',report[-1],flush=True)
        write(OUT/f'control_{tag(sigma)}.json',controls)
        write(OUT/f'comparisons_{tag(sigma)}.json',[dict(baseline=b,accuracy=bootstrap(tested[b],tested['full'],'mse'),control=bootstrap(controls[b],controls['full'],'cost')) for b in ('off','fixed','constant','diagonal')])
    write(OUT/'report.json',report)

if __name__=='__main__':main()
