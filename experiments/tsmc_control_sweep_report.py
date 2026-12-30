"""Report every predeclared sweep point, paired effects and absolute performance."""
import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


LABELS = dict(base='Base', covariance='Covariance', residual='Residual', full='Full', static_sensitivity='Static sensitivity')
COLORS = dict(base='#555555', covariance='#1b9e77', residual='#d95f02', full='#2166ac', static_sensitivity='#984ea3')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    args = parser.parse_args()
    report = json.loads((args.folder/'report.json').read_text())
    rows, comparisons = report['summaries'], report['comparisons']
    plt.rcParams.update({'font.size': 10, 'pdf.fonttype': 42, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, axes = plt.subplots(2, 3, figsize=(12, 7), sharex=True)
    metrics = [('cost', 'Total-cost reduction (%)'), ('fixed_tail_angle_rmse', 'Tail angle-RMSE reduction (%)'),
               ('control_energy', 'Control-energy reduction (%)')]
    for row, task in enumerate(('regulation', 'tracking')):
        for col, (metric, label) in enumerate(metrics):
            ax = axes[row, col]
            for mismatch, color, style in [(0., '#2166ac', 'o-'), (1., '#d95f02', 's--')]:
                data = sorted([c for c in comparisons if c['task']==task and c['mismatch']==mismatch
                               and c['baseline']=='base' and c['candidate']=='full' and metric in c], key=lambda c: c['sigma'])
                x = np.array([c['sigma'] for c in data])
                y = np.array([c[metric]['relative_reduction'] for c in data])*100
                bounds = np.array([c[metric]['ci95'] for c in data])*100
                ax.plot(x, y, style, color=color, label='Nominal plant' if mismatch==0 else 'Original mismatch')
                ax.fill_between(x, bounds[:, 0], bounds[:, 1], color=color, alpha=.15)
            ax.axhline(0, color='black', linewidth=.8)
            ax.set(ylabel=label, title=task.capitalize(), xlabel='Noise standard deviation (normalized)')
            ax.legend(fontsize=8)
    fig.suptitle('Full versus base: frozen controller settings; matched model calibration at each noise level')
    fig.tight_layout()
    for suffix in ('png', 'pdf'):
        fig.savefig(args.folder/f'noise_effects.{suffix}', dpi=180)
    plt.close(fig)

    # Separate axes keep rare-failure intervals from hiding nominal-plant gains.
    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    for row, task in enumerate(('regulation', 'tracking')):
        for col, mismatch in enumerate((0., 1.)):
            ax = axes[row, col]
            for candidate in ('covariance', 'residual', 'full'):
                data = sorted([c for c in comparisons if c['task']==task and c['mismatch']==mismatch
                               and c['baseline']=='base' and c['candidate']==candidate], key=lambda c: c['sigma'])
                x = np.array([c['sigma'] for c in data])
                y = np.array([c['cost']['relative_reduction'] for c in data])*100
                bounds = np.array([c['cost']['ci95'] for c in data])*100
                ax.plot(x, y, 'o-', color=COLORS[candidate], label=LABELS[candidate])
                if candidate=='full':
                    ax.fill_between(x, bounds[:, 0], bounds[:, 1], color=COLORS[candidate], alpha=.15,
                                    label='Full: paired 95% interval')
            ax.axhline(0, color='black', linewidth=.8)
            ax.set(xlabel='Noise standard deviation (normalized)', ylabel='Total-cost reduction vs base (%)',
                   title=f'{task.capitalize()} / '+('nominal' if mismatch==0 else 'mismatch'))
            ax.legend(fontsize=8)
    fig.suptitle('All noise levels; each plant/task has its own vertical scale')
    fig.tight_layout()
    for suffix in ('png', 'pdf'):
        fig.savefig(args.folder/f'noise_cost_effects.{suffix}', dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(2, 3, figsize=(12, 7), sharex=True)
    for row, task in enumerate(('regulation', 'tracking')):
        for col, (metric, label) in enumerate(metrics):
            ax = axes[row, col]
            for candidate in ('covariance', 'residual', 'full'):
                data = sorted([c for c in comparisons if c['task']==task and c['sigma']==.02
                               and c['baseline']=='base' and c['candidate']==candidate and metric in c], key=lambda c: c['mismatch'])
                x = np.array([c['mismatch'] for c in data])
                y = np.array([c[metric]['relative_reduction'] for c in data])*100
                bounds = np.array([c[metric]['ci95'] for c in data])*100
                ax.plot(x, y, 'o-', color=COLORS[candidate], label=LABELS[candidate])
                ax.fill_between(x, bounds[:, 0], bounds[:, 1], color=COLORS[candidate], alpha=.1)
            ax.axhline(0, color='black', linewidth=.8)
            ax.set(ylabel=label, title=task.capitalize(), xlabel='Parameter mismatch multiplier')
            ax.legend(fontsize=8)
    fig.suptitle('Mismatch sweep at fixed noise standard deviation 0.02')
    fig.tight_layout()
    for suffix in ('png', 'pdf'):
        fig.savefig(args.folder/f'mismatch_effects.{suffix}', dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    for row, task in enumerate(('regulation', 'tracking')):
        for col, mismatch in enumerate((0., 1.)):
            ax = axes[row, col]
            for method in LABELS:
                data = sorted([r for r in rows if r['task']==task and r['mismatch']==mismatch
                               and r['method']==method], key=lambda r: r['sigma'])
                ax.plot([r['sigma'] for r in data], [r['summary']['cost'] for r in data], 'o-',
                        color=COLORS[method], label=LABELS[method], linewidth=1.4)
            ax.set(xlabel='Noise standard deviation (normalized)', ylabel='Mean physical cost',
                   title=f'{task.capitalize()} / '+('nominal' if mismatch==0 else 'mismatch'))
            ax.legend(fontsize=8)
    fig.tight_layout()
    for suffix in ('png', 'pdf'):
        fig.savefig(args.folder/f'noise_absolute_cost.{suffix}', dpi=180)
    plt.close(fig)

    lines = ['# Noise and parameter-mismatch sweep', '',
             'All predeclared points are reported. Controller structure, H=50, lambda=1000, alpha=.02 and R=.02 are frozen from earlier validation.',
             'Noise levels have matched nominal mean/covariance calibrations and one common frozen encoder; sigma=.02 reuses the original model exactly.',
             'At every point all five controllers share the same model, initial states and zero-mean bounded noise. Parameter-mismatched plants are never used in model fitting.',
             '48 paired test episodes per point and method; 24 points; 5760 episodes. Fixed last-half metrics exclude failed episodes and are secondary to failure-penalized total cost.', '',
             '## Full versus base', '',
             '| Task | Sigma | Mismatch | Cost reduction | 95% paired CI | Angle RMSE reduction | Tail angle RMSE reduction | Input energy increase | Failures full/base |',
             '|---|---:|---:|---:|---|---:|---:|---:|---:|']
    for c in comparisons:
        if c['baseline']!='base' or c['candidate']!='full':
            continue
        group = {r['method']: r['summary'] for r in rows if r['task']==c['task'] and r['sigma']==c['sigma'] and r['mismatch']==c['mismatch']}
        bounds = c['cost']['ci95']
        tail = f"{100*c['fixed_tail_angle_rmse']['relative_reduction']:.2f}%" if 'fixed_tail_angle_rmse' in c else 'NA'
        lines.append(f"| {c['task']} | {c['sigma']:g} | {c['mismatch']:g} | {100*c['cost']['relative_reduction']:.2f}% | "
                     f"[{100*bounds[0]:.2f}%, {100*bounds[1]:.2f}%] | {100*c['angle_rmse']['relative_reduction']:.2f}% | "
                     f"{tail} | {-100*c['control_energy']['relative_reduction']:.2f}% | "
                     f"{100*group['full']['failed']:.2f}% / {100*group['base']['failed']:.2f}% |")
    lines += ['', '## All methods and absolute metrics', '',
              '| Task | Sigma | Mismatch | Method | Total cost | Angle RMSE | Tail angle RMSE | Input mean square | Saturation | Failure rate | Outside mean-fit domain |',
              '|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|']
    for r in rows:
        s = r['summary']; tail = f"{s['fixed_tail_angle_rmse']:.5f}" if s['fixed_tail_angle_rmse'] is not None else 'NA'
        lines.append(f"| {r['task']} | {r['sigma']:g} | {r['mismatch']:g} | {r['method']} | {s['cost']:.6f} | "
                     f"{s['angle_rmse']:.5f} | {tail} | {s['control_energy']:.4f} | {100*s['saturation_rate']:.2f}% | "
                     f"{100*s['failed']:.2f}% | {100*s['state_outside_mean_fit_fraction']:.2f}% |")
    lines += ['', '## Covariance calibration check', '',
              '| Sigma | Learned covariance error | Constant covariance error | Learned error at full actuator endpoints |',
              '|---:|---:|---:|---:|']
    for r in report['calibration']:
        if r['sigma']:
            lines.append(f"| {r['sigma']:g} | {100*r['covariance_test']['learned_covariance_relative_error']:.2f}% | "
                         f"{100*r['constant_covariance_test']['learned_covariance_relative_error']:.2f}% | "
                         f"{100*r['covariance_test_full_input_range']['learned_covariance_relative_error']:.2f}% |")
    lines += ['', 'Pointwise bootstrap intervals use paired episodes. They are not simultaneous intervals over the entire sweep.',
              'This sweep tests the existing controller and previous tuning; it does not establish performance of a separately retuned controller at every noise level.',
              'At zero noise the covariance derivative is zero, so covariance=base and full=residual. Constant covariance= residual for the same reason.',
              'Finite simulations do not prove the manuscript stability theorem.']
    (args.folder/'summary.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    print(json.dumps(dict(episodes=sum(r['episodes'] for r in rows),
                         completed_conditions=len(rows)//len(LABELS),
                         failed_episodes=sum(round(r['summary']['failed']*r['episodes']) for r in rows)), indent=2))


if __name__ == '__main__':
    main()
