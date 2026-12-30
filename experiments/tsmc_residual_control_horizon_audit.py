"""Paired control audit. Run from RDKRC2 with PYTHONPATH=experiments."""
import os
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '1'

from collections import deque
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
import json
import time

import numpy as np
import torch
from tsmc_control_validate import Controller, affine_preview_gain, riccati_gains, scenarios, simulate
from tsmc_koopman_kalman_pilot import deterministic_plant

MODELS = dict(bilinear='results/tsmc_control_sweep_20261201/model_sigma_0p02/model.pt',
              lifted='results/tsmc_koopman_kalman_lifted_20261202/model.pt')
CASES = list(product(('regulation', 'tracking'), (0., 1.)))
METHODS = ['zero', 'first', 'decay', 'oracle']
TRIALS, STEPS, SEED = 12, 300, 6720100

class Audit(Controller):
    def reset(self):
        super().reset()
        self.history = deque(maxlen=32)
        self.regressors = deque(maxlen=32)
        self.retention = []

    def estimate(self, feature):
        if not self.history:
            return np.zeros(self.model.h), 0.
        residual = np.array(self.history)
        features = np.array(self.regressors)
        center = features.mean(0)
        design = features - center
        average = residual.mean(0)
        slope = np.linalg.solve(design.T @ design + .1*np.eye(len(feature)),
                                design.T @ (residual-average))
        # Scalar lag-one least squares for uncentered total residuals.
        old, new = residual[:-1], residual[1:]
        retention = np.clip(np.sum(old*new)/(np.sum(old*old)+1e-12), 0., 1.)
        return average + (feature-center) @ slope, retention

    def action(self, x, reference, next_reference):
        start = time.perf_counter()
        z, zr, target = (self.lift(s) for s in (x, reference, next_reference))
        B, g = self.coupling(z)
        R = self.R / np.outer(g, g)
        K, Kr = riccati_gains(self.A, B, self.Q, R, self.Pf, self.horizon)
        effective = K @ (z-zr) + np.linalg.pinv(B, rcond=1e-10) @ (target-self.A@zr)
        candidate = np.clip(effective/g, -1, 1)
        error, retention = self.estimate(np.r_[z, candidate])
        if self.method == 'oracle':
            center = deterministic_plant(x, candidate*self.limit, self.mismatch)
            expectation = self.weights @ self.lift(center + self.nodes)
            error = expectation - (self.A @ z + B @ (candidate*g))
        if self.method in ('oracle', 'first'):
            effective += Kr @ error
        if self.method == 'decay':
            offsets = retention ** np.arange(self.horizon)[:, None] * error
            effective += affine_preview_gain(self.A, B, self.Q, R, self.Pf, offsets)
            self.retention.append(retention)
        requested = effective/g
        applied = np.clip(requested, -1, 1)
        self.feature = np.r_[z, applied]
        predicted = self.A@z + B@(applied*g)
        return applied*self.limit, predicted, dict(saturated=bool(np.any(abs(requested)>1)),
            q_delta_norm=0., latency=time.perf_counter()-start,
            input_outside_training=bool(np.any(applied*self.limit<0) or np.any(applied*self.limit>1)))

    def update(self, next_x, predicted):
        self.regressors.append(self.feature.copy())
        self.history.append(self.lift(next_x)-predicted)

def run(job):
    mode, case, method = job
    torch.set_num_threads(1)
    task, mismatch = CASES[case]
    scene = scenarios(SEED+case, TRIALS, STEPS, .02, task, mismatch)
    c = Audit(MODELS[mode])
    c.method, c.mismatch = method, mismatch
    nodes, weights = np.polynomial.legendre.leggauss(8)
    c.nodes = np.array(list(product(nodes, repeat=2)))*np.sqrt(3)*.02*c.scale
    c.weights = np.outer(weights, weights).ravel()/4
    if method == 'zero':
        baseline = Controller(MODELS[mode])
        x, ref = scene['initial'][0], scene['reference']
        np.testing.assert_allclose(c.action(x,*ref[:2])[0],baseline.action(x,*ref[:2])[0], atol=1e-12)
    rows = simulate(c, scene)[0]['trials']
    assert len(rows)==TRIALS and all(np.isfinite(r['cost']) for r in rows)
    return [dict(mode=mode, case=case, task=task, mismatch=mismatch, method=method, **r) for r in rows]

if __name__ == '__main__':
    jobs = list(product(MODELS, range(4), METHODS))
    rows = []
    with ProcessPoolExecutor(12) as pool:
        for result in pool.map(run, jobs):
            rows.extend(result)
    out = Path('results/residual_control_horizon_20261202')
    out.mkdir(exist_ok=True)
    (out/'episodes.json').write_text(json.dumps(rows, indent=2, allow_nan=False))
    stats = {}
    for mode in MODELS:
        costs = {}
        stats[mode] = {}
        rng = np.random.default_rng(6720200)
        idx = rng.integers(TRIALS, size=(10000,4,TRIALS))
        for method in METHODS:
            group = sorted((r for r in rows if r['mode']==mode and r['method']==method),
                           key=lambda r:(r['case'], r['trial']))
            assert len({(r['case'],r['trial']) for r in group})==4*TRIALS
            values = np.array([r['cost'] for r in group]).reshape(4,TRIALS)
            costs[method] = values[np.arange(4)[None,:,None],idx].mean((1,2))
            stats[mode][method] = dict(cost=values.mean(), failures=sum(r['failed'] for r in group),
                scenarios=values.mean(1).tolist(), comparisons={})
            for other in ('zero','first'):
                if other in costs and other != method:
                    change = 100*(costs[method]/costs[other]-1)
                    stats[mode][method]['comparisons'][other] = np.percentile(change,[2.5,97.5]).tolist()
    (out/'summary.json').write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats))
