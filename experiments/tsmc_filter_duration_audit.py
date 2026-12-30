"""Predeclared fixed-parameter long-duration filter diagnostic, not retuning."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import math
from pathlib import Path
import numpy as np
import torch
from tsmc_control_diagnose import BatchController, simulate_batch, checkpoint, read, write, average, bootstrap
from tsmc_control_validate import scenarios


def job(output, modelroot, config, mismatch, seed):
    torch.set_num_threads(1)
    folder=Path(output)/f'mismatch_{int(mismatch)}';folder.mkdir(exist_ok=True)
    scene=scenarios(seed,16,2000,.02,'tracking',mismatch)
    np.savez_compressed(folder/f'scene_{seed}.npz',**{k:scene[k] for k in ('initial','reference','noise')})
    results={}
    for name, alpha in [('off',0.),('slow',.002),('original',.02)]:
        c=dict(config,alpha=alpha)
        rows,arrays=simulate_batch(BatchController(checkpoint(modelroot,.02),c),scene)
        # Use the final 10 seconds, after ~95% of a constant-signal response for alpha=.002.
        for j,row in enumerate(rows):
            row['seed']=seed
            row['final10_rmse']=None;row['final10_std']=None;row['final10_bias']=None
            if not row['failed']:
                e=arrays['states'][j,1500:2000,0]-scene['reference'][1500:2000,0]
                row['final10_rmse']=float(np.sqrt(np.mean(e**2)))
                row['final10_std']=float(np.std(e));row['final10_bias']=float(abs(e.mean()))
        write(folder/f'{name}_{seed}.json',dict(config=c,trials=rows))
        np.savez_compressed(folder/f'{name}_{seed}.npz',**arrays)
        results[name]=rows
    return dict(mismatch=mismatch,seed=seed,rows=results)


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True)
    p.add_argument('--model-root',type=Path,default=Path('results/tsmc_control_sweep_20261201'))
    p.add_argument('--selection',type=Path,required=True);args=p.parse_args()
    args.output.mkdir(exist_ok=False)
    config=read(args.selection)['0p02']['covariance']['config']
    protocol=dict(config=config,alphas=[0,.002,.02],sigma=.02,task='tracking',mismatch=[0,1],steps=2000,dt=.02,
                  seed_blocks=[610003,620003,630003],trials_per_block=16,
                  tail='Final 10 seconds (1500:2000); failed episodes excluded from tail only',
                  filter_time_constants_seconds={str(a):-.02/math.log(1-a) for a in [.002,.02]},
                  scope='Fixed selected covariance controller; only alpha changes. Longer-duration follow-up, no reselection.')
    write(args.output/'protocol.json',protocol)
    by={m:{n:[] for n in ['off','slow','original']} for m in (0.,1.)}
    with ProcessPoolExecutor(max_workers=6) as pool:
        futures=[pool.submit(job,args.output,args.model_root,config,m,s+int(m)) for m in by for s in protocol['seed_blocks']]
        for f in as_completed(futures):
            r=f.result()
            for n,rows in r['rows'].items():by[r['mismatch']][n].extend(rows)
    summaries=[];comparisons=[]
    for m,methods in by.items():
        for n,rows in methods.items():
            rows.sort(key=lambda r:(r['seed'],r['trial']))
            s=average(rows)
            for k in ('final10_rmse','final10_std','final10_bias'):
                vals=[r[k] for r in rows if r[k] is not None];s[k]=float(np.mean(vals)) if vals else None
            summaries.append(dict(mismatch=m,method=n,summary=s,episodes=len(rows)))
        for b,c in [('off','slow'),('off','original'),('original','slow')]:
            comparisons.append(dict(mismatch=m,baseline=b,candidate=c,metrics={k:bootstrap(methods[b],methods[c],k)
                for k in ['cost','energy','failed','final10_rmse','final10_std','final10_bias']}))
    write(args.output/'report.json',dict(protocol=protocol,summaries=summaries,comparisons=comparisons))
    print('Completed fixed-parameter 40-second filter audit: 288 episodes.')


if __name__=='__main__':main()
