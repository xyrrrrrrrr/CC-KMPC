"""Paired trajectory checks and uncertainty across independent rollout seeds."""
import csv
import json
from pathlib import Path
import numpy as np
from audit import BASE, OUT, Study, write_json, verify_frozen, sha


KEYS = ['position_rmse_m', 'cost', 'input_jitter_rms',
        'saturation_fraction', 'correction_input_ratio']


def paired(a, b):
    values = 100 * (a / b - 1)
    rng = np.random.default_rng(6210)
    boot = values[rng.integers(len(values), size=(10000, len(values)))].mean(axis=1)
    return {'mean_percent_change': float(values.mean()),
            'ci95_percent_change': np.quantile(boot, [.025, .975]).tolist(),
            'improved_seeds': int(np.sum(a < b)), 'seeds': len(a)}


def main():
    flat, comparisons, checks, cases = [], [], [], []
    for stage in ['validation', 'test', 'offset', 'offset_control']:
        for p in sorted((OUT / stage).glob('*/*/*/metrics.json')):
            d = json.loads(p.read_text())
            baseline = json.loads((p.parent.parent / 'none' / 'metrics.json').read_text())
            assert [r['seed'] for r in d['rows']] == [r['seed'] for r in baseline['rows']]
            assert all(r['completed'] for r in d['rows'])
            row = {k: d[k] for k in ['stage', 'sigma', 'task', 'method', 'trials']}
            for key in KEYS:
                row[key] = d[key + '_mean']
            flat.append(row)
            comp = {k: row[k] for k in ['stage', 'sigma', 'task', 'method', 'trials']}
            comp['vs_none'] = {key: paired(np.array([r[key] for r in d['rows']]),
                                         np.array([r[key] for r in baseline['rows']]))
                               for key in ['position_rmse_m', 'cost', 'input_jitter_rms']}
            comparisons.append(comp)
            for traj in sorted(p.parent.glob('trial_*.npz')):
                with np.load(traj) as a, np.load(p.parent.parent / 'none' / traj.name) as b:
                    check = {'stage': stage, 'sigma': d['sigma'], 'task': d['task'],
                             'method': d['method'], 'trial': traj.stem,
                             'length': len(a['controls']),
                             'initial_state_equal': bool(np.array_equal(a['states'][0], b['states'][0])),
                             'reference_equal': bool(np.array_equal(a['references'], b['references'])),
                             'noise_equal': bool(np.array_equal(a['noise'], b['noise'])),
                             'all_finite': all(bool(np.isfinite(a[k]).all()) for k in a.files),
                             'max_abs_command': float(abs(a['controls']).max())}
                    checks.append(check)
                    assert check['length'] == 3000 and check['initial_state_equal']
                    assert check['reference_equal'] and check['noise_equal'] and check['all_finite']
                    assert check['max_abs_command'] <= .3 + 1e-12
            cases.append(d)
    write_json(OUT / 'paired_comparisons.json', comparisons)
    write_json(OUT / 'trajectory_checks.json', checks)
    with (OUT / 'summary.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(flat[0]))
        writer.writeheader(); writer.writerows(flat)
    write_json(OUT / 'summary.json', flat)

    # Compare bias on/off with identical base gains, references and noise draws.
    s = Study(BASE)
    signal = []
    try:
        for stage in ['offset', 'offset_control']:
            for d in cases:
                if d['stage'] != stage or d['method'] != 'none':
                    continue
                tag = 'sigma_' + f"{d['sigma']:g}".replace('.', 'p')
                folder = OUT / stage / tag / d['task'] / 'none'
                previous, current, noisefree, noise = [], [], [], []
                for p in sorted(folder.glob('trial_*.npz')):
                    with np.load(p) as a:
                        q = a['residual'] @ s.Binv.T
                        zn = s.encode(a['states'][1:])[0]
                        zclean = s.encode(a['states'][1:] - a['noise'])[0]
                        inc = (zn - zclean) @ s.Binv.T
                        previous.append(q[:-1]); current.append(q[1:])
                        noisefree.append(q - inc); noise.append(inc)
                    counterpart = OUT / ('offset_control' if stage == 'offset' else 'offset') / tag / d['task'] / 'none' / p.name
                    with np.load(p) as a, np.load(counterpart) as b:
                        assert np.array_equal(a['states'][0], b['states'][0])
                        assert np.array_equal(a['references'], b['references'])
                        assert np.array_equal(a['noise'], b['noise'])
                prev, cur = np.concatenate(previous), np.concatenate(current)
                nf, ns = np.concatenate(noisefree), np.concatenate(noise)
                signal.append({'stage': stage, 'sigma': d['sigma'], 'task': d['task'],
                    'lag1_uncentered_cosine': float(np.sum(prev * cur) / np.sqrt(np.sum(prev**2) * np.sum(cur**2))),
                    'persistence_skill_vs_zero': float(1 - np.sum((cur - prev)**2) / np.sum(cur**2)),
                    'mean_residual_energy_fraction': float(np.sum(cur.mean(0)**2) / np.mean(np.sum(cur**2, axis=1))),
                    'noisefree_error_energy': float(np.mean(np.sum(nf**2, axis=1))),
                    'noise_increment_energy': float(np.mean(np.sum(ns**2, axis=1)))})
        write_json(OUT / 'bias_signal_check.json', signal)
    finally:
        s.system.close()
    write_json(OUT / 'final_integrity.json', verify_frozen(BASE))
    write_json(OUT / 'audit_script_hashes.json', {p.name: sha(p) for p in Path(__file__).parent.glob('*.py')})
    print(json.dumps({'conditions': len(flat), 'verified_trajectories': len(checks),
                      'all_rollouts': sum(d['trials'] for d in cases), 'bias_signal': signal}))

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 10, 'pdf.fonttype': 42})
    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    colors = ['#555555', '#2B6CB0', '#C05621', '#38A169']
    for col, sigma in enumerate([.005, .02]):
        methods = ['none', 'lag_0.01', 'lag_1', 'lag_10']
        data = [np.mean([r['position_rmse_m'] for r in flat if r['stage'] == 'test'
                         and r['sigma'] == sigma and r['method'] == m]) * 1000 for m in methods]
        axes[0, col].bar(range(4), data, color=colors)
        axes[0, col].set_xticks(range(4), ['off', '0.01', '1', '10'])
        axes[0, col].set_xlabel('Residual gain (original setting)')
        axes[0, col].set_ylabel('Tracking RMSE (mm)')
        axes[0, col].set_title(f'Process-noise scale = {sigma:g}')
    for col, sigma in enumerate([.0005, .005]):
        methods = ['none', 'lag_1', 'ema_1']; x = np.arange(3)
        for off, stage, color, label in [(-.18, 'offset_control', '#718096', 'No servo bias'),
                                          (.18, 'offset', '#2B6CB0', 'Constant servo bias')]:
            data = [np.mean([r['position_rmse_m'] for r in flat if r['stage'] == stage
                            and r['sigma'] == sigma and r['method'] == m]) * 1000 for m in methods]
            axes[1, col].bar(x + off, data, width=.36, color=color, label=label)
        axes[1, col].set_xticks(x, ['Off', 'Lagged residual', 'Smoothed residual'])
        axes[1, col].set_ylabel('Tracking RMSE (mm)')
        axes[1, col].set_title(f'Matched setting, base gain 5, noise = {sigma:g}')
        axes[1, col].legend(frameon=False, fontsize=8)
    for ax in axes.flat:
        ax.spines[['top', 'right']].set_visible(False)
        ax.grid(axis='y', alpha=.2); ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(OUT / 'diagnosis.png', dpi=200)
    fig.savefig(OUT / 'diagnosis.pdf')
    plt.close(fig)


if __name__ == '__main__':
    main()
