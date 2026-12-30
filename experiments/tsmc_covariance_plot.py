"""Plot the complete fixed-protocol confirmation, including every seed."""
import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def corr(a):
    std = np.sqrt(np.maximum(np.diagonal(a, axis1=-2, axis2=-1), 1e-12))
    return a/(std[..., :, None]*std[..., None, :])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder', type=Path)
    args = p.parse_args()
    report = json.loads((args.folder/'report.json').read_text())
    rows = report['results']
    plt.rcParams.update({'font.size': 10, 'pdf.fonttype': 42, 'ps.fonttype': 42})
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.8))
    keys = ['learned_covariance_relative_error', 'learned_variance_relative_error',
            'learned_offdiagonal_relative_error', 'physical_learned_cross_relative_error']
    x = np.arange(len(keys))
    for offset, method, label, color in [(-.18, 'constant_baseline', 'Constant covariance', '#777777'),
                                        (.18, 'test', 'Conditional covariance head', '#1768AC')]:
        values = np.array([[r[method][key] for key in keys] for r in rows]) * 100
        axes[0].bar(x+offset, values.mean(0), .34, color=color, alpha=.8, label=label)
        for value in values:
            axes[0].scatter(x+offset, value, color='black', s=12, zorder=3)
    axes[0].set(xticks=x, xticklabels=['Covariance', 'Variance', 'Off-diagonal', 'Cross'],
                ylabel='Relative Frobenius error (%)', title='(a) All three covariance-training seeds')
    axes[0].tick_params(axis='x', labelrotation=20)
    axes[0].set_ylim(0, 57)
    axes[0].legend(fontsize=8, loc='upper center')
    # First seed and observable of largest training variance: no test-based picking.
    seed = rows[0]['seed']
    with np.load(args.folder/'final_test_covariances.npz') as data:
        truth, pred, baseline = data['empirical_cov'], data[f'predicted_{seed}'], data[f'constant_{seed}']
        coordinate = 2 + np.argmax(np.diagonal(baseline[0])[2:])
        angle = data['x'][:, 0]*np.pi
        axes[1].scatter(angle, truth[:, coordinate, coordinate], s=14, c='black', alpha=.65, label='Independent Monte Carlo')
        axes[1].scatter(angle, pred[:, coordinate, coordinate], s=13, c='#1768AC', alpha=.65, marker='x', label='Predicted')
        axes[1].axhline(baseline[0, coordinate, coordinate], c='#777777', ls='--', label='Constant')
        axes[1].set(xlabel='Current angle (rad)', ylabel='Learned-coordinate variance',
                    title=f'(b) State-dependent noise after lifting (z{coordinate})')
        axes[1].legend(fontsize=8)
        mask = np.triu(np.ones((truth.shape[-1]-2, truth.shape[-1]-2), dtype=bool), 1)
        true_corr, pred_corr, base_corr = [corr(a[:, 2:, 2:])[:, mask].ravel() for a in (truth, pred, baseline)]
        axes[2].scatter(true_corr, base_corr, s=3, c='#777777', alpha=.15, label='Constant')
        axes[2].scatter(true_corr, pred_corr, s=3, c='#1768AC', alpha=.15, label='Conditional head')
        axes[2].plot([-1, 1], [-1, 1], 'k--', lw=1)
        axes[2].set(xlabel='Monte Carlo correlation', ylabel='Predicted correlation',
                    title='(c) All learned-coordinate pairs', xlim=(-1.05, 1.05), ylim=(-1.05, 1.05))
        axes[2].legend(fontsize=8, markerscale=3)
    for ax in axes:
        ax.spines[['top', 'right']].set_visible(False)
    fig.tight_layout()
    fig.savefig(args.folder/'covariance_confirmation.png', dpi=200)
    fig.savefig(args.folder/'covariance_confirmation.pdf')
    plt.close(fig)


if __name__ == '__main__':
    main()
