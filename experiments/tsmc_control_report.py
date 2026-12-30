"""Summarize all conditions and paired ablations without selecting display trials."""
import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


LABELS = dict(base='Base', covariance='Covariance only', residual='Residual only', full='Full',
              static_sensitivity='Static sensitivity', tuned_nominal='Tuned nominal')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    args = parser.parse_args()
    report = json.loads((args.folder/'report.json').read_text())
    rows = report['summaries']
    selection = report['selection']
    plt.rcParams.update({'font.size': 10, 'pdf.fonttype': 42})
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.5))
    conditions = list(dict.fromkeys(row['condition'] for row in rows))
    methods = list(LABELS)
    for ax, condition in zip(axes.flat, conditions):
        group = {r['method']: r for r in rows if r['condition']==condition}
        x = np.arange(len(methods))
        ax.bar(x, [group[m]['summary']['cost'] for m in methods], color=['#999999', '#78A1C9', '#D6A56F', '#1768AC', '#A9BC92', '#AC8EC4'])
        ax.set(xticks=x, xticklabels=[LABELS[m] for m in methods], ylabel='Mean physical quadratic cost',
               title=condition.replace('_', ' / '))
        ax.tick_params(axis='x', labelrotation=25)
        ax.spines[['top', 'right']].set_visible(False)
    fig.tight_layout()
    fig.savefig(args.folder/'control_costs.png', dpi=180); fig.savefig(args.folder/'control_costs.pdf'); plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    contrasts = [next(c for c in report['comparisons'] if c['condition']==condition
                     and c['baseline']=='base' and c['candidate']=='full') for condition in conditions]
    for ax, key, title in zip(axes[:2], ['cost', 'angle_rmse'], ['Total-cost reduction (%)', 'Angle-RMSE reduction (%)']):
        value = np.array([c[key]['relative_reduction'] for c in contrasts])*100
        bounds = np.array([c[key]['ci95'] for c in contrasts])*100
        ax.errorbar(np.arange(len(conditions)), value, yerr=np.stack((value-bounds[:, 0], bounds[:, 1]-value)),
                    fmt='o', capsize=4, color='#1768AC')
        ax.set_ylabel(title)
    energy = []
    for condition in conditions:
        group = {r['method']: r['summary'] for r in rows if r['condition']==condition}
        energy.append(100*(group['full']['control_energy']/group['base']['control_energy']-1))
    axes[2].bar(np.arange(len(conditions)), energy, color='#D6A56F')
    axes[2].set_ylabel('Control-energy increase (%)')
    short = ['Reg./nom.', 'Reg./mismatch', 'Track/nom.', 'Track/mismatch']
    for ax in axes:
        ax.axhline(0, color='black', lw=.8, ls='--')
        ax.set(xticks=np.arange(len(conditions)), xticklabels=short)
        ax.tick_params(axis='x', labelrotation=25)
        ax.spines[['top', 'right']].set_visible(False)
    fig.suptitle('Full controller versus base: paired independent test episodes')
    fig.tight_layout()
    fig.savefig(args.folder/'control_effects.png', dpi=180); fig.savefig(args.folder/'control_effects.pdf'); plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(12, 7))
    pairing_audit = []
    for condition_index, (ax, condition) in enumerate(zip(axes.flat, conditions)):
        folder = args.folder/condition
        for method in methods:
            squared, initial_checks, limits = [], [], []
            for block in report['protocol']['test_seed_blocks']:
                seed = block+condition_index
                with np.load(folder/f'scenario_{seed}.npz') as scenario, np.load(folder/f'{method}_{seed}.npz') as data:
                    for trial in range(len(scenario['initial'])):
                        states, controls = data[f'states_{trial}'], data[f'controls_{trial}']
                        np.testing.assert_array_equal(states[0], scenario['initial'][trial])
                        assert np.max(np.abs(controls), initial=0) <= 8+1e-12
                        # Check every trajectory used the saved common disturbance sequence.
                        g, damping = (11.76, .7) if 'mismatch' in condition else (9.8, 1.)
                        old = states[:-1]
                        nominal = old+.02*np.stack((old[:, 1], -g*np.sin(old[:, 0])-damping*old[:, 1]+np.cos(old[:, 0])*controls[:, 0]), -1)
                        np.testing.assert_allclose(states[1:]-nominal, scenario['noise'][trial, :len(controls)], atol=1e-12, rtol=1e-10)
                        e = states[:, 0]-scenario['reference'][:len(states), 0]
                        padded = np.full(report['protocol']['steps']+1, np.nan); padded[:len(e)] = e**2
                        squared.append(padded)
            curve = np.nanmean(squared, axis=0)
            if method in ['base', 'covariance', 'residual', 'full']:
                ax.plot(np.arange(len(curve))*.02, curve, label=LABELS[method])
            pairing_audit.append(dict(condition=condition, method=method, paired_initial_noise_verified=True,
                                      input_limits_verified=True, episodes=len(squared)))
        ax.set(xlabel='Time (s)', ylabel='Empirical mean squared angle error', title=condition.replace('_', ' / '))
        ax.spines[['top', 'right']].set_visible(False)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(args.folder/'control_mean_square.png', dpi=180); fig.savefig(args.folder/'control_mean_square.pdf'); plt.close(fig)
    (args.folder/'pairing_audit.json').write_text(json.dumps(pairing_audit, indent=2))
    lines = ['# Controller validation results', '',
             'All methods use one frozen representation, covariance head, and independently refitted bilinear mean.',
             'Validation selection precedes independent test episodes. Cost includes input energy with the same physical weights for every method.', '',
             f"Selected settings: {selection['selected']}. Tuned nominal R: {selection['tuned_nominal_r']}.", '',
             '| Condition | Method | Cost | Angle RMSE | Input mean square | Saturation | Failures |',
             '|---|---|---:|---:|---:|---:|---:|']
    for row in rows:
        s = row['summary']
        lines.append(f"| {row['condition']} | {row['method']} | {s['cost']:.5f} | {s['angle_rmse']:.5f} | {s['control_energy']:.4f} | {100*s['saturation_rate']:.2f}% | {100*s['failed']:.2f}% |")
    lines += ['', '## Paired cost reductions (positive favors candidate)', '',
              '| Condition | Comparison | Reduction | Paired bootstrap 95% CI |', '|---|---|---:|---:|']
    for comparison in report['comparisons']:
        metric = comparison['cost']
        lines.append(f"| {comparison['condition']} | {comparison['candidate']} vs {comparison['baseline']} | {100*metric['relative_reduction']:.2f}% | [{100*metric['ci95'][0]:.2f}%, {100*metric['ci95'][1]:.2f}%] |")
    lines += ['', 'Constant covariance + residual is mathematically identical to residual only for this state-sensitivity surrogate; it is not counted as a separately simulated algorithm.',
              'Static sensitivity averages J_f^T J_f on covariance training conditions and applies the selected full-controller weight.',
              'Tests cover one pendulum, sigma=0.02, regulation and sinusoidal tracking, nominal and fixed-parameter-mismatch dynamics.',
              'Three independent rollout-seed blocks are not three independently learned representations. No stability theorem is established by these finite simulations.',
              'Failure metrics and fixed missing-step penalties are retained. Any mean-square curve after a failure would be a surviving-episode average; consult failure counts.']
    (args.folder/'summary.md').write_text('\n'.join(lines)+'\n')


if __name__ == '__main__':
    main()
