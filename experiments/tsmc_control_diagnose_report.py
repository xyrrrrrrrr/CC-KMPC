"""Diagnose cost decomposition, held-out performance and validation tradeoffs."""
import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from tsmc_control_diagnose import read, write, tag, eligible, bootstrap, METRICS


COLORS=dict(base='#555555',covariance='#1b9e77',residual='#d95f02',full='#2166ac',static='#984ea3',full_positive='#c51b7d',original='#a6761d')
LABELS=dict(base='Tuned base',covariance='Tuned covariance',residual='Tuned residual',full='Tuned full (optional components)',
            static='Tuned static',full_positive='Full (both active)',original='Original full settings')


def global_summaries(folder, report):
    summaries=[]; comparisons=[]; failure_pairs=[]
    for sigma in report['protocol']['sigmas']:
        grouped={m:[] for m in report['selection'][tag(sigma)]}
        for i,(task,mismatch) in enumerate(report['protocol']['test']['conditions']):
            condition=f'{task}_sigma_{tag(sigma)}_m_{tag(mismatch)}'
            for block in report['protocol']['test']['seed_blocks']:
                seed=block+i
                for method in grouped:
                    rows=read(folder/'test'/condition/f'{method}_{seed}.json')['trials']
                    for row in rows:
                        row['prefix_stage_cost']=row['tracking_cost']+row['input_cost']
                        row['paired_success_cost']=None if row['failed'] else row['cost']
                    grouped[method].extend(rows)
        for method,trials in grouped.items():
            summary={k:float(np.mean([r[k] for r in trials if r[k] is not None]))
                     if any(r[k] is not None for r in trials) else None for k in METRICS}
            costs=np.array([r['cost'] for r in trials]);cut=np.quantile(costs,.9)
            summary['cost_cvar90']=float(costs[costs>=cut].mean())
            summaries.append(dict(sigma=sigma,method=method,episodes=len(trials),summary=summary))
        # Stratified resampling: equal task/mismatch mixture retained in every draw.
        for b,c in [('base','full'),('base','full_positive'),('static','full'),('original','full'),('base','original')]:
            metrics={}
            for key in ('cost','tracking_cost','input_cost','failure_penalty','prefix_stage_cost','paired_success_cost','energy','tail_angle_rmse','tail_angle_std','tail_q95','tail_q99',
                        'peak_abs_error','input_increment_rms','failed'):
                aa=np.array([r[key] if r[key] is not None else np.nan for r in grouped[b]]).reshape(4,48)
                bb=np.array([r[key] if r[key] is not None else np.nan for r in grouped[c]]).reshape(4,48)
                rng=np.random.default_rng(710001);draws=rng.integers(0,48,(4000,4,48));groups=np.arange(4)[None,:,None]
                a=aa[groups,draws];d=bb[groups,draws];valid=np.isfinite(a)&np.isfinite(d)
                av=np.nanmean(np.where(valid,a,np.nan),axis=(1,2));bv=np.nanmean(np.where(valid,d,np.nan),axis=(1,2))
                mask=np.isfinite(aa)&np.isfinite(bb);am=aa[mask].mean();bm=bb[mask].mean()
                metric=dict(absolute_reduction=float(am-bm),absolute_ci95=np.quantile(av-bv,[.025,.975]).tolist(),
                            paired_completed_episodes=int(mask.sum()))
                if am>1e-12 and np.all(av>1e-12):
                    metric.update(relative_reduction=float(1-bm/am),relative_ci95=np.quantile(1-bv/av,[.025,.975]).tolist())
                metrics[key]=metric
            comparisons.append(dict(sigma=sigma,baseline=b,candidate=c,metrics=metrics))
        for index,(task,mismatch) in enumerate(report['protocol']['test']['conditions']):
            for j in range(48):
                b=grouped['base'][48*index+j];c=grouped['full_positive'][48*index+j]
                if b['failed'] or c['failed']:
                    failure_pairs.append(dict(sigma=sigma,task=task,mismatch=mismatch,seed=b['seed'],trial=b['trial'],
                        baseline_failed=b['failed'],candidate_failed=c['failed'],baseline_steps=b['completed_steps'],
                        candidate_steps=c['completed_steps'],baseline_cost=b['cost'],candidate_cost=c['cost']))
    output=dict(summaries=summaries,comparisons=comparisons,
                scope='Equal mixture of four tasks/plants; stratified episode bootstrap; tail metrics pairwise completed only')
    write(folder/'aggregate_report.json',output)
    write(folder/'failure_pairs.json',failure_pairs)
    return output


def frontier(records,family):
    rows=[r for r in records if eligible(r['config'],family) and r['summary']['failed']==0]
    rows=sorted(rows,key=lambda r:r['summary']['energy']);best=float('inf');out=[]
    for r in rows:
        err=r['summary']['tracking_cost']
        if err<best-1e-14:
            out.append(r);best=err
    return out


def main():
    p=argparse.ArgumentParser();p.add_argument('folder',type=Path);args=p.parse_args()
    report=read(args.folder/'report.json');aggregate=global_summaries(args.folder,report)
    plt.rcParams.update({'font.size':10,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(2,2,figsize=(11,7.5));pareto=[]
    for ax,sigma in zip(axes.flat,report['protocol']['sigmas']):
        records=read(args.folder/f'sigma_{tag(sigma)}'/'validation_summary.json')
        for family in ('base','full','static'):
            front=frontier(records,family)
            ax.plot([r['summary']['energy'] for r in front],[r['summary']['tracking_cost'] for r in front],
                    'o-',color=COLORS[family],label=LABELS[family],markersize=4)
            pareto.extend(dict(r, sigma=sigma, family=family) for r in front)
        ax.set(title=f'Noise standard deviation {sigma:g}',xlabel='Input mean square',ylabel='Physical tracking cost (without input penalty)')
        ax.legend(fontsize=8)
    fig.suptitle('Validation tradeoff envelopes among evaluated candidates (not held-out test claims)')
    fig.tight_layout()
    for ext in ('png','pdf'):fig.savefig(args.folder/f'validation_tradeoffs.{ext}',dpi=180)
    plt.close(fig);write(args.folder/'validation_frontiers.json',pareto)

    fig,axes=plt.subplots(2,2,figsize=(12,7.5))
    methods=['base','full','full_positive','static','original']
    for ax,sigma in zip(axes.flat,report['protocol']['sigmas']):
        group={r['method']:r['summary'] for r in aggregate['summaries'] if r['sigma']==sigma}
        pos=np.arange(len(methods));bottom=np.zeros(len(methods))
        for key,label,color in [('tracking_cost','Tracking','#7fbf7b'),('input_cost','Input penalty','#80b1d3'),('failure_penalty','Failure penalty','#e08214')]:
            val=np.array([group[m][key] for m in methods]);ax.bar(pos,val,bottom=bottom,label=label,color=color);bottom+=val
        ax.set(title=f'Noise standard deviation {sigma:g}',ylabel='Mean total physical cost',xticks=pos,
               xticklabels=['Base','Full\noptional','Full\nactive','Static','Original'])
        ax.legend(fontsize=8)
    fig.suptitle('Held-out cost decomposition: equal mixture of four tasks/plants')
    fig.tight_layout()
    for ext in ('png','pdf'):fig.savefig(args.folder/f'test_cost_decomposition.{ext}',dpi=180)
    plt.close(fig)

    lines=['# Controller diagnosis after aligned tuning','',
           'Same frozen representation and noise-matched mean/covariance checkpoints as prior sweep. New validation and held-out test seeds.',
           'Coarse joint R/lambda/alpha grid, followed by H/velocity-weight refinement around each family optimum. This is a finite search, not proof of globally optimal tuning.',
           'Component shutdown is permitted; the positive-full row separately requires both components active. Identical selected controllers share one simulated result and do not add independent evidence.', '',
           '## Held-out equal-mixture comparison', '',
           '| Sigma | Comparison | Total-cost reduction | Stratified 95% CI | Energy reduction | Tail RMSE reduction |',
           '|---:|---|---:|---|---:|---:|']
    for c in aggregate['comparisons']:
        v=c['metrics']['cost'];e=c['metrics']['energy'];t=c['metrics']['tail_angle_rmse'];ci=v.get('relative_ci95',[0,0])
        lines.append(f"| {c['sigma']:g} | {c['candidate']} vs {c['baseline']} | {100*v.get('relative_reduction',0):.3f}% | "
                     f"[{100*ci[0]:.3f}%, {100*ci[1]:.3f}%] | {100*e.get('relative_reduction',0):.3f}% | {100*t.get('relative_reduction',0):.3f}% |")
    lines+=['','## Selected parameters','','| Sigma | Method | R | Lambda | Alpha | H | Velocity weight |','|---:|---|---:|---:|---:|---:|---:|']
    for s,methods in report['selection'].items():
        for method,r in methods.items():
            c=r['config'];lines.append(f"| {s} | {method} | {c['r']} | {c['uncertainty']:g} | {c['alpha']} | {c['horizon']} | {c['qvelocity']} |")
    lines+=['','## All test conditions','','| Task | Sigma | Mismatch | Method | Cost | Tail RMSE | Tail std | Tail q99 | Peak error | Input energy | Input increment RMS | Failure count |',
            '|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in report['summaries']:
        s=r['summary']
        lines.append(f"| {r['task']} | {r['sigma']:g} | {r['mismatch']:g} | {r['method']} | {s['cost']:.5f} | "
                     f"{s['tail_angle_rmse']:.5f} | {s['tail_angle_std']:.5f} | {s['tail_q99']:.5f} | {s['peak_abs_error']:.5f} | "
                     f"{s['energy']:.4f} | {s['input_increment_rms']:.4f} | {round(s['failed']*r['episodes'])}/{r['episodes']} |")
    lines+=['','Temporal q95/q99 are computed within each completed episode and then averaged; CVaR90 in JSON is over episode costs.',
            'Tail metrics exclude failed episodes and cannot replace the failure-penalized primary metric. Input increments are a sampled variation proxy, not a formal proof of sliding-mode chattering.',
            'Test intervals are paired episodes with fixed learned model, not model-training uncertainty. Full/static have more combinations because they have extra hyperparameters; all common parameter values and validation trajectories are shared.']
    (args.folder/'summary.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps(aggregate['comparisons'],indent=2))


if __name__=='__main__':main()
