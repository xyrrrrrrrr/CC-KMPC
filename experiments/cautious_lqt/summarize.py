"""Aggregate paired episodes and benchmark serial Franka compute only."""
import json
from collections import defaultdict
import time
import numpy as np
import torch
from train import OUT,MODES
from pilot import initialize,suite
from rkvae import System

def main():
    torch.set_num_threads(1)
    groups=defaultdict(list)
    for job in suite():
        file=OUT/'trials'/('_'.join(map(str,job))+'.json')
        packet=json.loads(file.read_text())
        assert tuple(packet['job'])==job
        groups[job[:-1]].extend(packet['rows'])
    def f(x):
        return format(x,'.6g')
    def table(header,rows):
        print('| '+' | '.join(header)+' |')
        print('|'+'---|'*len(header))
        for row in rows:
            print('| '+' | '.join(v if isinstance(v,str) else f(v) for v in row)+' |')
    print('## 3. Stage I Representation Diagnostics (Pendulum & Franka)')
    rep=[]
    cov=[]
    for system in ('damping','franka'):
        for mode in MODES:
            for variant in ('damped','plain','legacy'):
                data=json.loads((OUT/f'{system}_{mode}_{variant}.json').read_text())
                rep.append([system,mode,variant,*[data[k] for k in ('one','ten','rec','sigma','std','jac')]])
                for block,metrics in data.get('cov',{}).items():
                    cov.append([system,mode,block,*metrics])
    table(['System','Mode','Variant','1-step MSE','10-step MSE','Recon MSE','Mean sigma','SD sigma','Mean Jacobian norm'],rep)
    print('\n## 4. Stage II Covariance Calibration Diagnostics')
    table(['System','Mode','Block','NLL','NMSE phys','NMSE full','First-order share'],cov)
    out=defaultdict(list)
    for job,rows in groups.items():
        task,mode,var,sigma,k,roll,shift=job
        assert len(rows)==len(set(r['seed'] for r in rows))==(5 if task in ('eight','star') else 50)
        def avg(key):
            return np.mean([r[key] for r in rows])
        def mx(key):
            return max(r[key] for r in rows)
        if 'ratios' in rows[0]:
            ratios=np.array([r['ratios'] for r in rows])
            out['ab'].append([task,roll,avg('trace'),mx('maxtrace'),avg('adj'),mx('maxadj'),
                ratios.min(),np.median(ratios),ratios.max(),avg('success'),avg('cost'),avg('tail')])
        if task=='unstable':
            continue
        out[task].append([var,sigma,k,'shift' if shift else roll,avg('rmse2')**.5,avg('cost'),avg('effort'),
            avg('violation'),mx('maxvio'),avg('ms') if task in ('eight','star') else avg('success'),
            *([] if task in ('eight','star') else [avg('tail')])])
    print('\n## 5. Open-Loop vs. Closed-Loop Jacobian Rollout Diagnostic')
    table(['Plant','Rollout','Mean tr Sigma','Max','Mean tr Lambda','Max','Min rho','Median','Max','MS %','Cost','Tail'],out['ab'])
    head=['Variant','Noise','kappa','Rollout/probe','RMSE','Cost','Input cost','Violation %','Max violation']
    print('\n## 6. Pilot Control & 4-Variant Ablation Results\n\n### 6.1 Pendulum')
    table(head+['MS %','Tail'],out['damping'])
    print('\n### 6.2 Franka Eight & Star')
    table(['Task']+head+['ms/step'],[[task]+r for task in ('eight','star') for r in out[task]])
    print('\n### 6.3 Safety Sweep & Latency Breakdown')
    table(head+['MS %','Tail'],out['boundary'])
    env=System('franka')
    try:
        latency=[]
        for mode in MODES:
            c,*_=initialize(env,mode,'V4',1.5,'closed_loop',False,'eight')
            x,u,_=__import__('train').tensor_data('franka','val',14,7)
            xs=x.flatten(0,1).numpy()
            times=[]
            for i in range(320):
                start=time.perf_counter()
                c.compute_control(xs[i],xs[i:i+9])
                elapsed=(time.perf_counter()-start)*1000
                if i>=20:
                    times.append([*c.diag['timing'][:2],elapsed])
            times=np.array(times)
            latency.append([mode,*[f(m)+' +/- '+f(s) for m,s in zip(times.mean(0),times.std(0))]])
        table(['Mode','Rollout/Jac/ref ms','Backward ms','Total ms'],latency)
    finally:
        env.close()
    print('Episodes',sum(map(len,groups.values())))
if __name__=='__main__':
    main()

