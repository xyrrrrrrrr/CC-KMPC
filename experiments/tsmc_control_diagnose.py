"""Aligned tuning and multi-metric diagnosis of the current Section V controller.

No controller redesign or retraining. Independent validation and new held-out
test episodes. Batched execution is numerically checked against scalar code.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import itertools
import json
import os
from pathlib import Path
import shutil
import time

for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '1'
import numpy as np
import torch
from tsmc_control_validate import Controller, scenarios, plant_step


SIGMAS = [0., .005, .02, .04]
FAMILIES = ['base', 'covariance', 'residual', 'full', 'static']
METRICS = ['cost', 'tracking_cost', 'input_cost', 'failure_penalty', 'angle_rmse', 'velocity_rmse',
           'energy', 'tail_angle_rmse', 'tail_angle_std', 'tail_abs_bias', 'tail_q95', 'tail_q99',
           'peak_abs_error', 'input_increment_rms', 'input_total_variation', 'saturation', 'failed',
           'outside_fit', 'tail_cost']


def write(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding='utf-8')


def read(path):
    return json.loads(path.read_text())


def tag(x):
    return f'{x:g}'.replace('.', 'p')


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def config_id(config):
    return hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[:16]


def canonical(config):
    c = dict(config)
    if c['uncertainty']==0:
        c['static'] = False
    return c


def checkpoint(root, sigma):
    return Path(root)/f'model_sigma_{tag(sigma)}'/'model.pt'


class BatchController:
    """Same scalar-input feedback and physical normalization, vectorized episodes."""
    def __init__(self, path, config, static=None):
        c = Controller(path, horizon=config['horizon'], r=config['r'], uncertainty=config['uncertainty'],
                       residual_alpha=config['alpha'])
        self.scalar, self.config = c, config
        self.A, self.B0, self.Bb = c.A, c.B0[:, 0], c.Bb[:, 0]
        self.Q = c.Q.copy(); self.Q[1, 1] = config['qvelocity']*c.scale[1]**2
        self.R, self.Pf = float(c.R[0, 0]), self.Q.copy()
        self.static = static
        self.layers = [(layer.weight.detach().numpy().copy(), layer.bias.detach().numpy().copy())
                       for layer in c.model.net.encode_feature if isinstance(layer, torch.nn.Linear)]
        self.muW = c.model.net.fc_mu.weight.detach().numpy().copy()
        self.muB = c.model.net.fc_mu.bias.detach().numpy().copy()
        self.origin = self.features(np.zeros((1, 2)))@self.muW.T+self.muB

    def features(self, normalized_x):
        out = normalized_x
        for W, b in self.layers:
            out = np.tanh(out@W.T+b)
        return out

    def lift(self, x):
        normalized = np.asarray(x)/self.scalar.scale
        return np.concatenate((normalized, self.features(normalized)@self.muW.T+self.muB-self.origin), axis=-1)

    def reset(self, n):
        self.rhat = np.zeros((n, len(self.A)))

    def sensitivity(self, z):
        c = self.scalar
        if self.static is not None:
            return np.broadcast_to(self.static, (len(z), *self.static.shape))
        hidden = np.tanh(z@c.W1[:, :c.model.h].T+c.b1)
        raw = hidden@c.W2.T+c.b2
        derivative = (c.W2[None]*(1-hidden**2)[:, None, :])@c.W1[:, :c.model.h]
        split = c.model.h*c.model.rank
        jac1 = derivative[:, :split]*np.repeat(c.cs, c.model.rank)[None, :, None]
        d = raw[:, split:]
        root = np.sqrt(np.logaddexp(0, d)+1e-8)
        sig = np.exp(-np.logaddexp(0, -d))
        jac2 = derivative[:, split:]*(c.cs[None]*sig/(2*root))[:, :, None]
        jac = np.concatenate((jac1, jac2), axis=1)
        return np.swapaxes(jac, -1, -2)@jac

    def action(self, x, zr, zn):
        z = self.lift(x); B = self.B0+z@self.Bb.T
        q = np.broadcast_to(self.Q, (len(x), *self.Q.shape)).copy()
        if self.config['uncertainty']:
            q += self.config['uncertainty']*self.sensitivity(z)
        P = np.broadcast_to(self.Pf, q.shape).copy()
        for _ in range(self.config['horizon']-1):
            PA = P@self.A
            PB = (P@B[..., None])[..., 0]
            S = self.R+np.sum(B*PB, axis=1)
            v = PB@self.A
            P = q+self.A.T@PA-v[:, :, None]*v[:, None, :]/S[:, None, None]
            P = .5*(P+np.swapaxes(P, -1, -2))
        PB = (P@B[..., None])[..., 0]
        Kr = -PB/(self.R+np.sum(B*PB, axis=1))[:, None]
        Kx = Kr@self.A
        ff = np.sum(B*(zn-zr@self.A.T), axis=1)/np.maximum(np.sum(B**2, axis=1), 1e-30)
        nominal = (np.sum(Kx*(z-zr), axis=1)+np.sum(Kr*self.rhat, axis=1)+ff)*8
        applied = np.clip(nominal, -8, 8)
        prediction = z@self.A.T+B*(applied/8)[:, None]
        return applied, prediction, np.abs(nominal)>8

    def update(self, next_x, prediction):
        alpha = self.config['alpha']
        self.rhat = (1-alpha)*self.rhat+alpha*(self.lift(next_x)-prediction)


def trial_metrics(states, controls, saturated, counts, failed, ref, steps):
    rows = []
    for j, count in enumerate(counts):
        state, u = states[j, :count+1], controls[j, :count]
        err = state-ref[:count+1]
        track = 5*err[:count, 0]**2+.1*err[:count, 1]**2
        penalty = 100*(steps-count)/steps
        row = dict(cost=float((track.sum()+.02*np.sum(u**2))/steps+penalty),
                   tracking_cost=float(track.sum()/steps), input_cost=float(.02*np.sum(u**2)/steps),
                   failure_penalty=float(penalty), angle_rmse=float(np.sqrt(np.mean(err[:, 0]**2))),
                   velocity_rmse=float(np.sqrt(np.mean(err[:, 1]**2))), energy=float(np.mean(u**2)) if count else 0.,
                   tail_angle_rmse=None, tail_angle_std=None, tail_abs_bias=None, tail_q95=None, tail_q99=None,
                   tail_cost=None, peak_abs_error=float(np.max(np.abs(err[:, 0]))),
                   input_increment_rms=float(np.sqrt(np.mean(np.diff(u)**2))) if count>1 else 0.,
                   input_total_variation=float(np.sum(np.abs(np.diff(u)))),
                   saturation=float(np.mean(saturated[j, :count])) if count else 0., failed=bool(failed[j]),
                   outside_fit=float(np.mean(np.any(np.abs(state)>[1.2, 2.], axis=1))), completed_steps=int(count), trial=j)
        if not failed[j] and count==steps:
            tail = err[steps//2:steps, 0]; ut = u[steps//2:steps]
            row.update(tail_angle_rmse=float(np.sqrt(np.mean(tail**2))), tail_angle_std=float(np.std(tail)),
                       tail_abs_bias=float(abs(np.mean(tail))), tail_q95=float(np.quantile(abs(tail), .95)),
                       tail_q99=float(np.quantile(abs(tail), .99)),
                       tail_cost=float(np.mean(track[steps//2:steps]+.02*ut**2)))
        rows.append(row)
    return rows


def simulate_batch(ctrl, scene):
    n, steps = scene['noise'].shape[:2]
    ctrl.reset(n); x = scene['initial'].copy()
    states = np.full((n, steps+1, 2), np.nan); states[:, 0] = x
    controls = np.full((n, steps), np.nan); saturation = np.zeros((n, steps), bool)
    active = np.ones(n, bool); failed = np.zeros(n, bool); counts = np.zeros(n, int)
    zr = ctrl.lift(scene['reference'])
    g, b = 9.8+1.96*scene['mismatch'], 1-.3*scene['mismatch']
    for k in range(steps):
        if not active.any():
            break
        u, pred, sat = ctrl.action(x, zr[k], zr[k+1])
        nxt = x+.02*np.stack((x[:, 1], -g*np.sin(x[:, 0])-b*x[:, 1]+np.cos(x[:, 0])*u), -1)+scene['noise'][:, k]
        bad = ~np.isfinite(nxt).all(1) | np.any(np.abs(nxt)>[np.pi, 8.], axis=1)
        if np.any(~np.isfinite(nxt[active])):
            raise FloatingPointError('Nonfinite state in batch; do not silently drop episode')
        states[active, k+1] = nxt[active]; controls[active, k] = u[active]; saturation[active, k] = sat[active]
        counts[active] += 1
        ctrl.update(nxt, pred)
        failed |= active & bad; active &= ~bad
        x = np.where(active[:, None], nxt, 0.)
        ctrl.rhat[~active] = 0
    rows = trial_metrics(states, controls, saturation, counts, failed, scene['reference'], steps)
    return rows, dict(states=states, controls=controls, saturation=saturation, counts=counts)


def average(rows):
    return {key: float(np.mean([r[key] for r in rows if r[key] is not None]))
            if any(r[key] is not None for r in rows) else None for key in METRICS}


def conditions():
    return [(task, mismatch) for task in ('regulation', 'tracking') for mismatch in (0., 1.)]


def validate_job(modelroot, out, sigma, config):
    torch.set_num_threads(1)
    folder = Path(out)/f'sigma_{tag(sigma)}'/'validation'; folder.mkdir(parents=True, exist_ok=True)
    path = folder/f'{config_id(config)}.json'
    if path.exists():
        return read(path)
    static = np.load(Path(modelroot)/f'model_sigma_{tag(sigma)}'/'static_sensitivity.npy') if config['static'] else None
    ctrl = BatchController(checkpoint(modelroot, sigma), config, static)
    results, allrows = [], []
    for i, (task, mismatch) in enumerate(conditions()):
        scene = scenarios(410001+i, 8, 400, sigma, task, mismatch)
        rows, _ = simulate_batch(ctrl, scene)
        results.append(dict(task=task, mismatch=mismatch, summary=average(rows)))
        allrows.extend(rows)
    result = dict(config=config, config_id=config_id(config), sigma=sigma, summary=average(allrows), conditions=results)
    write(path, result)
    return result


def eligible(config, family, positive=False):
    l, a, s = config['uncertainty'], config['alpha'], config['static']
    if family=='base': return l==0 and a==0
    if family=='covariance': return not s and a==0 and (l>0 if positive else True)
    if family=='residual': return l==0 and (a>0 if positive else True)
    if family=='full': return not s and ((l>0 and a>0) if positive else True)
    if family=='static': return (s or l==0) and ((l>0 and a>0) if positive else True)
    raise ValueError(family)


def pick(records, family, positive=False):
    pool = [r for r in records if eligible(r['config'], family, positive)]
    return min(pool, key=lambda r: (r['summary']['cost'], r['config_id']))


def initialize(args):
    args.output.mkdir(parents=True, exist_ok=False)
    source = args.output/'source'; source.mkdir()
    names = ['tsmc_control_diagnose.py', 'test_tsmc_diagnose.py', 'tsmc_control_validate.py', 'tsmc_moments.py']
    for name in names:
        shutil.copy2(Path(__file__).parent/name, source/name)
    protocol = dict(model_root=str(args.model_root), sigmas=SIGMAS,
                    checkpoints={tag(s): digest(checkpoint(args.model_root, s)) for s in SIGMAS},
                    stage1=dict(R=[.005, .01, .02, .05, .1], uncertainty=[0., 100., 300., 1000., 3000., 10000.],
                                alpha=[0., .002, .005, .02, .05, .1], horizon=50, qvelocity=.1),
                    stage2=dict(horizons=[20, 50, 100], qvelocity=[.05, .1, .2],
                                rule='each family stage1 optimum and positive-full optimum; vary horizon and qvelocity at fixed stage1 R/lambda/alpha'),
                    families=FAMILIES, positive_full_reported=True,
                    validation=dict(seeds=[410001+i for i in range(4)], trials=8, steps=400, conditions=conditions()),
                    selection='mean failure-penalized physical cost across four validation conditions; component shutdown permitted and disclosed',
                    test=dict(seed_blocks=[510001, 520001, 530001], trials_per_block=16, steps=400,
                              conditions=conditions()),
                    fairness='same model, all common R/H/Q candidates, common validation episodes, fixed physical evaluation; full/static have more structural hyperparameter combinations',
                    evaluation='physical 5*theta_error^2+.1*omega_error^2+.02*u^2; missing steps cost 100; last 200 steps for completed episodes',
                    noise='zero-mean iid bounded uniform as prior study',
                    scope='existing bilinear surrogate only; one frozen representation; fixed mean/covariance calibration per sigma; no controller redesign',
                    source_hashes={name: digest(source/name) for name in names})
    write(args.output/'protocol.json', protocol)


def run_jobs(args, jobs):
    records = {s: [] for s in SIGMAS}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(validate_job, args.model_root, args.output, s, c) for s, c in jobs]
        for i, f in enumerate(as_completed(futures)):
            result = f.result(); records[result['sigma']].append(result)
            if (i+1)%40==0 or i+1==len(futures):
                print(json.dumps(dict(phase='validation_progress', completed=i+1, total=len(futures))), flush=True)
    return records


def tune(args):
    if not (args.output/'protocol.json').exists():
        initialize(args)
    if (args.output/'selection.json').exists():
        raise ValueError('Selection locked; cannot tune after final test starts')
    p = read(args.output/'protocol.json')['stage1']; configs = {}
    for r, lam, alpha, static in itertools.product(p['R'], p['uncertainty'], p['alpha'], (False, True)):
        c = canonical(dict(r=r, uncertainty=lam, alpha=alpha, static=static, horizon=50, qvelocity=.1))
        configs[config_id(c)] = c
    records = run_jobs(args, [(s, c) for s in SIGMAS for c in configs.values()])
    stage2 = {}
    for s in SIGMAS:
        for family, positive in [(f, False) for f in FAMILIES]+[('full', True)]:
            best = pick(records[s], family, positive)
            for h, q in itertools.product((20, 50, 100), (.05, .1, .2)):
                c = dict(best['config'], horizon=h, qvelocity=q)
                stage2[(s, config_id(c))] = c
    more = run_jobs(args, [(s, c) for (s, _), c in stage2.items()])
    selection = {}
    for s in SIGMAS:
        unique = {r['config_id']: r for r in records[s]+more[s]}
        allrecords = list(unique.values())
        chosen = {f: pick(allrecords, f) for f in FAMILIES}
        chosen['full_positive'] = pick(allrecords, 'full', True)
        chosen['original'] = dict(config=dict(r=.02, uncertainty=1000., alpha=.02, static=False, horizon=50, qvelocity=.1))
        selection[tag(s)] = chosen
        write(args.output/f'sigma_{tag(s)}'/'validation_summary.json', allrecords)
    write(args.output/'selection.json', selection)
    print(json.dumps(dict(phase='selection_locked', selected={s: {m: r['config'] for m, r in methods.items()}
                                                            for s, methods in selection.items()})), flush=True)


def test_job(modelroot, output, sigma, task, mismatch, seed, choices):
    torch.set_num_threads(1)
    name = f'{task}_sigma_{tag(sigma)}_m_{tag(mismatch)}'
    folder = Path(output)/'test'/name; folder.mkdir(parents=True, exist_ok=True)
    scene = scenarios(seed, 16, 400, sigma, task, mismatch)
    np.savez_compressed(folder/f'scene_{seed}.npz', **{k: scene[k] for k in ('initial', 'reference', 'noise')})
    cache, summary = {}, {}
    for method, record in choices.items():
        c = record['config']; identifier = config_id(c)
        if identifier not in cache:
            static = np.load(Path(modelroot)/f'model_sigma_{tag(sigma)}'/'static_sensitivity.npy') if c['static'] else None
            ctrl = BatchController(checkpoint(modelroot, sigma), c, static)
            rows, arrays = simulate_batch(ctrl, scene)
            for row in rows: row['seed'] = seed
            cache[identifier] = rows, arrays
        rows, arrays = cache[identifier]
        write(folder/f'{method}_{seed}.json', dict(config=c, trials=rows, summary=average(rows)))
        np.savez_compressed(folder/f'{method}_{seed}.npz', **arrays)
        summary[method] = average(rows)
    return dict(condition=name, seed=seed, summary=summary, unique_controllers=len(cache))


def bootstrap(baseline, candidate, key, seed=610001):
    pairs = [(b[key], c[key]) for b, c in zip(baseline, candidate) if b[key] is not None and c[key] is not None]
    if not pairs: return None
    b, c = np.array(pairs).T
    rng = np.random.default_rng(seed); ids = rng.integers(0, len(b), (4000, len(b)))
    diff = b[ids].mean(1)-c[ids].mean(1)
    result = dict(absolute_reduction=float(b.mean()-c.mean()), absolute_ci95=np.quantile(diff, [.025, .975]).tolist(), paired_episodes=len(b))
    if b.mean()>1e-12 and np.all(b[ids].mean(1)>1e-12):
        rel = 1-c[ids].mean(1)/b[ids].mean(1)
        result.update(relative_reduction=float(1-c.mean()/b.mean()), relative_ci95=np.quantile(rel, [.025, .975]).tolist())
    return result


def aggregate(args):
    selection = read(args.output/'selection.json'); summaries, comparisons, audit = [], [], []
    for sigma in SIGMAS:
        for i, (task, mismatch) in enumerate(conditions()):
            name = f'{task}_sigma_{tag(sigma)}_m_{tag(mismatch)}'; folder = args.output/'test'/name
            combined = {}
            for method in selection[tag(sigma)]:
                trials = []
                for block in (510001, 520001, 530001):
                    seed = block+i
                    rows = read(folder/f'{method}_{seed}.json')['trials']; trials.extend(rows)
                    with np.load(folder/f'scene_{seed}.npz') as scene, np.load(folder/f'{method}_{seed}.npz') as data:
                        for j, count in enumerate(data['counts']):
                            states, u = data['states'][j, :count+1], data['controls'][j, :count]
                            np.testing.assert_array_equal(states[0], scene['initial'][j])
                            assert np.max(np.abs(u), initial=0)<=8+1e-12
                            old = states[:-1]; g, b = 9.8+1.96*mismatch, 1-.3*mismatch
                            nominal = old+.02*np.stack((old[:, 1], -g*np.sin(old[:, 0])-b*old[:, 1]+np.cos(old[:, 0])*u), -1)
                            np.testing.assert_allclose(states[1:]-nominal, scene['noise'][j, :count], atol=2e-12, rtol=1e-10)
                            assert abs(rows[j]['cost']-rows[j]['tracking_cost']-rows[j]['input_cost']-rows[j]['failure_penalty'])<1e-12
                combined[method] = trials
                summary = average(trials)
                costs = np.array([r['cost'] for r in trials]); cutoff = np.quantile(costs, .9)
                summary.update(cost_p90=float(cutoff), cost_cvar90=float(np.mean(costs[costs>=cutoff])))
                summaries.append(dict(condition=name, sigma=sigma, task=task, mismatch=mismatch,
                                      method=method, episodes=len(trials), summary=summary, config=selection[tag(sigma)][method]['config']))
                audit.append(dict(condition=name, method=method, episodes=len(trials), initial_noise_limits_cost_verified=True))
            for b, c in [('base', 'covariance'), ('base', 'residual'), ('base', 'full'), ('base', 'full_positive'),
                         ('static', 'full'), ('original', 'full'), ('covariance', 'full_positive')]:
                comparisons.append(dict(condition=name, sigma=sigma, task=task, mismatch=mismatch, baseline=b, candidate=c,
                                        metrics={k: bootstrap(combined[b], combined[c], k) for k in METRICS}))
    report = dict(protocol=read(args.output/'protocol.json'), selection=selection, summaries=summaries, comparisons=comparisons)
    write(args.output/'report.json', report); write(args.output/'pairing_audit.json', audit)


def run_test(args):
    selection = read(args.output/'selection.json'); protocol = read(args.output/'protocol.json')
    assert all(digest(checkpoint(args.model_root, s))==protocol['checkpoints'][tag(s)] for s in SIGMAS)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = []
        for sigma in SIGMAS:
            for i, (task, mismatch) in enumerate(conditions()):
                for block in (510001, 520001, 530001):
                    futures.append(pool.submit(test_job, args.model_root, args.output, sigma, task, mismatch, block+i, selection[tag(sigma)]))
        for f in as_completed(futures):
            print(json.dumps(dict(phase='test', **f.result())), flush=True)
    aggregate(args)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model-root', type=Path, default=Path('results/tsmc_control_sweep_20261201'))
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--phase', choices=['tune', 'test', 'aggregate'], required=True)
    p.add_argument('--workers', type=int, default=12)
    args = p.parse_args(); torch.set_num_threads(1)
    if args.phase=='tune': tune(args)
    elif args.phase=='test': run_test(args)
    else: aggregate(args)


if __name__=='__main__':
    main()
