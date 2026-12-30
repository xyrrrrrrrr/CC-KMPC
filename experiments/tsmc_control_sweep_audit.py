"""Post-run checks and failure details; no fitting, tuning, or result filtering."""
import argparse
import json
from pathlib import Path
import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('folder', type=Path)
    args = parser.parse_args()
    report = json.loads((args.folder/'report.json').read_text())
    failures, zero_checks = [], []
    for row in report['summaries']:
        folder = args.folder/row['condition']; method = row['method']
        for block in report['protocol']['test_seed_blocks']:
            seed = block+int(row['task']=='tracking')
            result = json.loads((folder/f'{method}_{seed}.json').read_text())
            if row['sigma'] == 0 and method in ('covariance', 'full', 'static_sensitivity'):
                counterpart = 'base' if method=='covariance' else 'residual'
                with np.load(folder/f'{method}_{seed}.npz') as actual, np.load(folder/f'{counterpart}_{seed}.npz') as baseline:
                    for key in actual.files:
                        np.testing.assert_array_equal(actual[key], baseline[key])
                zero_checks.append(dict(condition=row['condition'], method=method, counterpart=counterpart, seed=seed))
            for trial in result['trials']:
                if not trial['failed']:
                    continue
                with np.load(folder/f'{method}_{seed}.npz') as data:
                    states = data[f"states_{trial['trial']}"]
                    last = states[-1]
                    crossed = np.flatnonzero(np.any(np.abs(states)>[1.2, 2.], axis=1))
                    failures.append(dict(condition=row['condition'], method=method, seed=seed, trial=trial['trial'],
                                         completed_steps=trial['completed_steps'], last_state=last.tolist(),
                                         criterion=('nonfinite' if not np.isfinite(last).all() else
                                                    '+'.join(name for name, value, bound in zip(('angle', 'velocity'), last, (np.pi, 8.)) if abs(value)>bound)),
                                         first_step_outside_mean_fit_box=int(crossed[0]) if len(crossed) else None,
                                         cost=trial['cost']))
    result = dict(failed_episodes=len(failures), failures=failures,
                  exact_zero_noise_covariance_equivalence_checks=zero_checks,
                  all_zero_noise_equivalences_passed=True)
    (args.folder/'failure_audit.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(dict(failed_episodes=len(failures), zero_noise_checks=len(zero_checks),
                         failure_criteria={k: sum(r['criterion']==k for r in failures) for k in sorted({r['criterion'] for r in failures})}), indent=2))
    for c in report['comparisons']:
        if c['sigma']==.04 and c['task']=='tracking' and c['mismatch']==0:
            print(json.dumps(dict(baseline=c['baseline'], candidate=c['candidate'], cost=c['cost'],
                                  tail_cost=c.get('tail_cost'), energy=c['control_energy']), indent=2))


if __name__ == '__main__':
    main()
