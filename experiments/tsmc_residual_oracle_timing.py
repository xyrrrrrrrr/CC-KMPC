"""Separate residual timing from the choice of compensation gain, new fixed seeds."""
import argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
from pathlib import Path
import shutil
import numpy as np
import torch
from tsmc_control_falsification import ProbeController,summarize
from tsmc_control_diagnose import read,write,checkpoint,tag,simulate_batch,average,bootstrap,digest
from tsmc_control_validate import scenarios


class CurrentOracle(ProbeController):
    def reset(self,n):
        super().reset(n);self.errors=[];self.iterations=[];self.fallback_count=0

    def action(self,x,zr,zn):
        # Fixed point: r_current=E[lift(x_next)|current x, proposed applied u]-M(z,u).
        # No realized future noise enters this expectation. First iteration uses zero residual.
        self.rhat[:]=0
        u,pred,sat=super().action(x,zr,zn)
        for step in range(24):
            self.rhat=self.true_previous.copy()
            un,pred,sat=super().action(x,zr,zn)
            error=float(np.max(abs(un-u)));u=un
            if error<1e-9:break
        if error>=1e-9:
            # The scalar saturated action map sends [-8,8] to itself, hence
            # action(u)-u has opposite endpoint signs. Bisection finds a root
            # without assuming the fixed-point iteration is contractive.
            self.fallback_count+=1
            lo=np.full(len(x),-8.);hi=np.full(len(x),8.)
            z=self.lift(x);B=self.B0+z@self.Bb.T
            sigma,mismatch=self.oracle;g,b=9.8+1.96*mismatch,1-.3*mismatch
            for _ in range(42):
                mid=(lo+hi)/2
                mu=x+.02*np.stack((x[:,1],-g*np.sin(x[:,0])-b*x[:,1]+np.cos(x[:,0])*mid),-1)
                y=mu[:,None]+self.quad_nodes[None]*np.sqrt(3)*sigma*self.scalar.scale
                lifted=self.lift(y.reshape(-1,2)).reshape(len(x),len(self.quad_nodes),-1)
                self.rhat=np.einsum('bph,p->bh',lifted,self.quad_weights)-(z@self.A.T+B*(mid/8)[:,None])
                un,pred,sat=super().action(x,zr,zn)
                lo=np.where(un>mid,mid,lo);hi=np.where(un>mid,hi,mid)
            error=float(np.max(abs(un-mid)));u=un
        if error>=1e-7:raise ArithmeticError(f'Oracle equation unresolved: {error}')
        self.errors.append(error);self.iterations.append(step+1)
        return u,pred,sat


def worker(modelroot,out,chosen,sigma,mismatch,seed):
    torch.set_num_threads(1);path=checkpoint(modelroot,sigma)
    config=dict(chosen[tag(sigma)]['full'],alpha=0.)
    scene=scenarios(seed,16,400,sigma,'tracking',mismatch)
    folder=out/f'tracking_sigma_{tag(sigma)}_m_{tag(mismatch)}';folder.mkdir(exist_ok=True)
    np.savez_compressed(folder/f'scene_{seed}.npz',**{k:scene[k] for k in ('initial','reference','noise')})
    results={};diagnostics=[]
    cases=[('off',False,False,False),('oracle_delayed',True,False,False),('oracle_current',True,True,False),
           ('affine_oracle_delayed',True,False,True),('affine_oracle_current',True,True,True)]
    for name,oracle,current,affine in cases:
        cls=CurrentOracle if current else ProbeController
        ctrl=cls(path,config,oracle=(sigma,mismatch) if oracle else None,affine=affine)
        rows,arrays=simulate_batch(ctrl,scene)
        for j,count in enumerate(arrays['counts']):
            x=arrays['states'][j,:count+1];u=arrays['controls'][j,:count];g,b=9.8+1.96*mismatch,1-.3*mismatch
            nominal=x[:-1]+.02*np.stack((x[:-1,1],-g*np.sin(x[:-1,0])-b*x[:-1,1]+np.cos(x[:-1,0])*u),-1)
            np.testing.assert_allclose(x[1:]-nominal,scene['noise'][j,:count],atol=2e-12,rtol=1e-10)
            assert np.max(abs(u),initial=0)<=8;rows[j]['seed']=seed
        diag=dict(sigma=sigma,mismatch=mismatch,seed=seed,method=name)
        if current:
            diag.update(fixedpoint_max_final_input_error=max(ctrl.errors),mean_iterations=float(np.mean(ctrl.iterations)),
                        unconverged_steps=int(np.sum(np.array(ctrl.errors)>=1e-7)),bisection_fallback_steps=ctrl.fallback_count)
        diagnostics.append(diag)
        write(folder/f'{name}_{seed}.json',dict(config=config,trials=rows,diagnostics=diag))
        np.savez_compressed(folder/f'{name}_{seed}.npz',**arrays);results[name]=rows
    return dict(sigma=sigma,mismatch=mismatch,seed=seed,results=results,diagnostics=diagnostics)


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True)
    p.add_argument('--parent',type=Path,default=Path('results/tsmc_control_falsification_20261202'))
    p.add_argument('--model-root',type=Path,default=Path('results/tsmc_control_sweep_20261201'))
    p.add_argument('--workers',type=int,default=8);args=p.parse_args()
    args.output.mkdir(exist_ok=False,parents=True)
    chosen=read(args.parent/'protocol.json')['chosen']
    write(args.output/'protocol.json',dict(chosen=chosen,seed_blocks=[1020001,1030001,1040001],sigmas=[.02,.04],
        mismatch=[0.,1.],task='tracking',steps=400,trials=16,source_hash=digest(__file__),
        oracle='Current conditional mean oracle solved jointly with applied action: fixed-point tolerance 1e-9, max 24 iterations, followed by 42-step bracketed bisection if needed; hard error if final action equation discrepancy >=1e-7. No realized future noise. Diagnostic only.',
        selection='None; retain all variants. New independent seeds; retain prior model and control settings.'))
    for f in ['tsmc_residual_oracle_timing.py','tsmc_control_falsification.py']:
        shutil.copy2(Path(__file__).parent/f,args.output/f)
    groups={};diags=[]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        fs=[pool.submit(worker,args.model_root,args.output,chosen,s,m,seed+int(m)) for s in (.02,.04) for m in (0.,1.) for seed in (1020001,1030001,1040001)]
        for i,f in enumerate(as_completed(fs)):
            r=f.result();d=groups.setdefault((r['sigma'],r['mismatch']),{})
            for name,rows in r['results'].items():d.setdefault(name,[]).extend(rows)
            diags.extend(r['diagnostics']);print(f'{i+1}/{len(fs)} blocks completed',flush=True)
    summaries=[];comparisons=[]
    for (s,m),methods in sorted(groups.items()):
        for name,rows in methods.items():
            rows.sort(key=lambda r:(r['seed'],r['trial']))
            summaries.append(dict(sigma=s,mismatch=m,method=name,episodes=len(rows),summary=average(rows)))
        pairs=[('off',n) for n in methods if n!='off']+[('oracle_delayed','oracle_current'),('affine_oracle_delayed','affine_oracle_current')]
        for b,c in pairs:
            comparisons.append(dict(sigma=s,mismatch=m,baseline=b,candidate=c,metrics={k:bootstrap(methods[b],methods[c],k)
                for k in ['cost','energy','failed','tail_angle_rmse','tail_angle_std','tail_q99']}))
    write(args.output/'report.json',dict(summaries=summaries,comparisons=comparisons,diagnostics=diags))


if __name__=='__main__':main()
