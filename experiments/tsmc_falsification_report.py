"""Export all follow-up comparisons and standalone diagnostic figures."""
import argparse
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def read(p):return json.loads(p.read_text())


def main():
    p=argparse.ArgumentParser();p.add_argument('folder',type=Path);args=p.parse_args();root=args.folder
    covariance=read(root/'covariance_report.json');residual=read(root/'residual_report.json')
    timing=read(root/'oracle_timing_converged'/'report.json')
    lines=['# Fixed-parameter falsification results','',
      'Positive reduction means the candidate improves on its explicitly named baseline. Exploratory paired bootstrap intervals are not adjusted for multiple comparisons.',
      'Tail metrics use jointly successful trajectories. Oracle variants are offline diagnostics, not deployable algorithms. All oracle-timing results below use the converged solver.','']
    for title,data,group in [('Covariance: equal mixture',covariance,'aggregate_comparisons'),
                             ('Residual: equal mixture',residual,'aggregate_comparisons'),
                             ('Current vs delayed residual oracle',timing,'comparisons')]:
        lines += [f'## {title}','','| Sigma | Mismatch | Candidate | Baseline | Cost reduction | 95% CI | Energy reduction | Tail RMSE reduction |',
                  '|---:|---:|---|---|---:|---|---:|---:|']
        for r in data[group]:
            c=r['metrics']['cost'];ci=c.get('relative_ci95',[0.,0.]);e=r['metrics']['energy'];t=r['metrics']['tail_angle_rmse']
            lines.append(f"| {r['sigma']:g} | {r.get('mismatch','mixture')} | {r['candidate']} | {r['baseline']} | {100*c.get('relative_reduction',0):.3f}% | "
                         f"[{100*ci[0]:.3f}%, {100*ci[1]:.3f}%] | {100*e.get('relative_reduction',0):.3f}% | {100*t.get('relative_reduction',0):.3f}% |")
        lines.append('')
    (root/'summary.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    plt.rcParams.update({'font.size':10,'pdf.fonttype':42,'axes.spines.right':False,'axes.spines.top':False})
    pairs=[('tuned_base','tuned_full','Tuned full vs tuned base'),('tuned_static_active','tuned_full','Tuned full vs active static'),
           ('matched_off','matched_dynamic','Dynamic vs no covariance'),('matched_static','matched_dynamic','Dynamic vs fixed matrix'),
           ('matched_static_direction','matched_dynamic','Dynamic vs fixed direction'),
           ('matched_shuffled_direction','matched_dynamic','Dynamic vs shuffled direction')]
    fig,axes=plt.subplots(1,2,figsize=(13,4.5),sharey=True)
    for ax,s in zip(axes,[.02,.04]):
        for i,(b,c,label) in enumerate(pairs):
            r=next(r for r in covariance['aggregate_comparisons'] if r['sigma']==s and r['baseline']==b and r['candidate']==c)
            m=r['metrics']['cost'];v=100*m['relative_reduction'];lo,hi=100*np.array(m['relative_ci95'])
            ax.errorbar(v,i,xerr=np.array([[v-lo],[hi-v]]),fmt='o',color='#2166ac',capsize=3)
        ax.axvline(0,color='#777777',linestyle='--',linewidth=1)
        ax.set(title=f'Noise sigma = {s:g}',xlabel='Total cost reduction (%)',yticks=np.arange(len(pairs)),yticklabels=[p[2] for p in pairs])
    axes[0].invert_yaxis();fig.suptitle('New test seeds: covariance-channel probes (positive is better for dynamic)')
    fig.tight_layout()
    for ext in ['png','pdf']:fig.savefig(root/f'covariance_probes.{ext}',dpi=180)
    plt.close(fig)
    factor=read(root/'factor_invariance_audit.json')['records'];fig,axes=plt.subplots(1,2,figsize=(10,4))
    for s,color in [(.02,'#2166ac'),(.04,'#b2182b')]:
        rows=[r for r in factor if r['sigma']==s]
        x=[r['slope'] for r in rows]
        axes[0].plot(x,[r['covariance_relative_change'] for r in rows],'o-',label=f'sigma={s}',color=color)
        axes[1].plot(x,[100*r['input_rms_change_relative_to_original'] for r in rows],'o-',label=f'sigma={s}',color=color)
    axes[0].set(ylabel='Relative covariance difference',xlabel='State-dependent factor rotation slope',ylim=(0,1.5e-16))
    axes[1].set(ylabel='RMS action change / original RMS (%)',xlabel='State-dependent factor rotation slope')
    for ax in axes:ax.legend()
    fig.suptitle('Equivalent covariance, different factor-Jacobian feedback')
    fig.tight_layout()
    for ext in ['png','pdf']:fig.savefig(root/f'factor_invariance.{ext}',dpi=180)
    plt.close(fig)
    print('Summary and two standalone diagnostic figures exported.')


if __name__=='__main__':main()
