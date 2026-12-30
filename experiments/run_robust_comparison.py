"""Run the four robust baselines through the common RKVAE evaluation protocol."""
import argparse
import json
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
EVAL = ROOT / 'experiments' / 'rkvae.py'


def checkpoint(args, system):
    if system == 'damping':
        root = Path(args.damping_checkpoint)
    else:
        root = Path(args.franka_checkpoint)
    return root


def parameter_args(params):
    flags = {
        'gain_scale': '--gain-scale', 'mpc_horizon': '--mpc-horizon',
        'tube_radius': '--tube-radius', 'eso_observer_gain': '--eso-observer-gain',
        'eso_compensation_gain': '--eso-compensation-gain', 'hinf_gamma': '--hinf-gamma',
        'hinf_disturbance': '--hinf-disturbance', 'ftsmc_lambda': '--ftsmc-lambda',
        'ftsmc_alpha': '--ftsmc-alpha', 'ftsmc_k1': '--ftsmc-k1',
        'ftsmc_k2': '--ftsmc-k2', 'ftsmc_beta': '--ftsmc-beta',
        'ftsmc_boundary': '--ftsmc-boundary',
    }
    result = []
    for key, flag in flags.items():
        if key in params:
            result.extend([flag, str(params[key])])
    return result


def run(args):
    output_root = Path(args.output_root)
    systems = args.systems
    methods = args.methods
    params = {}
    if args.params_file:
        params = json.loads(Path(args.params_file).read_text())
    for system in systems:
        ckpt = checkpoint(args, system)
        tasks = ('regulation',) if system == 'damping' else tuple(args.franka_tasks)
        for method in methods:
            # Classical state controllers do not use the learned Koopman branch,
            # while Koopman robust controllers use the selected lifted model.
            mode = 'lifted'
            for sigma in args.sigmas:
                for task in tasks:
                    tag = f'{method}_{task}_sigma{sigma:g}'.replace('.', '')
                    out = output_root / system / tag
                    metrics = out / 'metrics.json'
                    if metrics.exists() and len(json.loads(metrics.read_text()).get('trials', [])) >= args.trials:
                        print('EXISTS', out, flush=True)
                        continue
                    command = [sys.executable, str(EVAL), 'evaluate',
                               '--checkpoint', str(ckpt), '--mode', mode,
                               '--controller', method, '--sigma', str(sigma),
                               '--seed', str(args.seed), '--trials', str(args.trials),
                               '--horizon', str(args.horizon_damping if system == 'damping' else args.horizon_franka),
                               '--control-r', str(args.control_r), '--threads', str(args.threads),
                               '--output', str(out)]
                    command += parameter_args(params.get(system, {}).get(method, {}))
                    if system == 'franka':
                        command += ['--task', task]
                    if metrics.exists():
                        command.insert(command.index('--sigma'), '--resume')
                    print('RUN', system, method, task, sigma, flush=True)
                    subprocess.run(command, check=True)
    protocol = {
        'systems': systems, 'methods': methods, 'sigmas': args.sigmas,
        'trials': args.trials, 'seed': args.seed,
        'damping_checkpoint': str(args.damping_checkpoint),
        'franka_checkpoint': str(args.franka_checkpoint),
        'params_file': str(args.params_file) if args.params_file else None,
        'parameters': params,
        'definition': {
            'tube_mpc': 'finite-horizon Koopman MPC with ancillary tube feedback and input tightening',
            'eso': 'Koopman residual extended-state observer with disturbance compensation',
            'hinf': 'nominal physical-model discrete H-infinity state feedback',
            'ftsmc': 'physical-state fast terminal sliding-mode control',
        },
    }
    output_root.mkdir(parents=True, exist_ok=True)
    (output_root / 'protocol.json').write_text(json.dumps(protocol, indent=2))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output-root', type=Path, default=ROOT / 'results/robust_comparison')
    p.add_argument('--damping-checkpoint', type=Path,
                   default=ROOT / 'results/e2_pendulum_norm_sampled_z_sigma002_theta2_eta001_200ep_gpu/train/best_lifted.pt')
    p.add_argument('--franka-checkpoint', type=Path,
                   default=ROOT / 'results/e2_franka_e2_wide_norm_sampled_z_sigma001_200ep_cpu/rkvae_train/best_lifted.pt')
    p.add_argument('--systems', nargs='+', choices=('damping', 'franka'), default=('damping', 'franka'))
    p.add_argument('--methods', nargs='+', choices=('tube_mpc', 'eso', 'hinf', 'ftsmc'),
                   default=('tube_mpc', 'eso', 'hinf', 'ftsmc'))
    p.add_argument('--sigmas', nargs='+', type=float, default=(0., .002, .003, .005))
    p.add_argument('--franka-tasks', nargs='+', choices=('eight', 'star'), default=('eight', 'star'))
    p.add_argument('--trials', type=int, default=100)
    p.add_argument('--seed', type=int, default=10001)
    p.add_argument('--horizon-damping', type=int, default=200)
    p.add_argument('--horizon-franka', type=int, default=3000)
    p.add_argument('--control-r', type=float, default=.1)
    p.add_argument('--threads', type=int, default=1)
    p.add_argument('--params-file', type=Path, default=None)
    run(p.parse_args())
