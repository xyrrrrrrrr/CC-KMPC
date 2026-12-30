"""Replay paired trajectories and measure face-specific safety and accuracy."""

from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from itertools import product
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch
from stage1 import MODES, write_json

from experiments.route1_heteroscedastic import closed_loop as base, rank3
from experiments.route1_heteroscedastic.control import assemble_case, make_scenarios
from experiments.route1_heteroscedastic.panda_noise import DisturbedPanda
from experiments.route1_heteroscedastic.wall_design import SIDES, masks


KAPPAS = (1., 1.6449, 2., 2.5, 3., 4.)
SWEEPS = ("1A", "eight-2B")
CURVES = ("Const-Cov", "JacBlock-Diag", "JacBlock-LRD", "Const-Cov+Shift", "JacBlock-LRD+Shift")
CONTEXT = {}


def setup(root, output, designs, scenarios, zone_design):
    base.setup(root, output, designs, scenarios, False)
    CONTEXT.update(root=root, output=output, designs=designs, scenarios=scenarios, zones=zone_design)


def make_jobs(scenarios, designs):
    for (system, mode, model_seed), record in designs.items():
        assert record["selected"]
        for scenario in scenarios.values():
            if scenario.system != system:
                continue
            seeds = base.PENDULUM_SEEDS if system == "pendulum" else base.FRANKA_SEEDS
            shard = 20 if system == "pendulum" else 2
            for noise in base.BACKGROUNDS:
                methods = base.METHODS if noise == base.BACKGROUNDS[-1] else base.METHODS[:-2]
                for method in methods:
                    if method == base.DETERMINISTIC:
                        kappas = (0.,)
                    elif scenario.name in SWEEPS and method in CURVES:
                        kappas = KAPPAS
                    else:
                        kappas = (base.KAPPA,)
                    for kappa in kappas:
                        for i in range(0, len(seeds), shard):
                            label = method.replace("JacBlock-LRD", rank3.RANK3) if system == "franka" else method
                            yield base.Job(scenario.name, mode, model_seed, noise, label, kappa, seeds[i:i+shard])


def controller(case, output, scenario, job):
    method = job.method
    if method.startswith(rank3.RANK3):
        if rank3.RANK3 not in case.heads:
            case.heads[rank3.RANK3] = rank3.load(output, case.model, case.mode, case.seed)
        case = replace(case, heads={**case.heads, "JacBlock-LRD": case.heads[rank3.RANK3]})
        method = method.replace(rank3.RANK3, "JacBlock-LRD")
    return case.controller(scenario, method, job.sigma, job.kappa)


def replay(job):
    output = CONTEXT["output"]
    scenario = CONTEXT["scenarios"][job.scenario]
    if scenario.system == "franka" and base.PANDA is None:
        base.PANDA = DisturbedPanda()
    case = base.worker_case(scenario.system, job.mode, job.model_seed)
    ctl = controller(case, output, scenario, job)
    zones = CONTEXT["zones"][job.scenario]
    bands = {side: masks(scenario, zones[side]) for side in SIDES}
    episodes = []
    for seed in job.seeds:
        row, trace = base.episode(scenario, case, ctl, job, seed, retain=True, limit_steps=None)
        for side, mask in bands.items():
            depth = trace["depth"][mask, zones[side]]
            error = trace["error"][mask]
            row[f"{side}_steps"] = int(mask.sum())
            row[f"{side}_violations"] = int((depth > 1e-12).sum())
            row[f"{side}_risk_pct"] = float(100 * (depth > 1e-12).mean())
            row[f"{side}_rmse"] = float(np.sqrt(np.mean(np.square(error))))
        episodes.append(row)
    write_json(output / "shards" / f"{job.stem}.json", episodes)
    return job.stem, len(episodes), sum(row["qp_failures"] for row in episodes)


def run_grid(root, output, designs, scenarios, zone_design, workers):
    import multiprocessing as mp

    (output / "shards").mkdir(parents=True, exist_ok=True)
    jobs = list(make_jobs(scenarios, designs))
    manifest = [job.stem for job in jobs]
    assert len(manifest) == len(set(manifest))
    counts = dict(episodes=sum(len(job.seeds) for job in jobs),
                  steps=sum(len(job.seeds) * scenarios[job.scenario].steps for job in jobs))
    path = output / "jobs.json"
    current = dict(**counts, shards=manifest)
    if path.is_file():
        assert current == json.loads(path.read_text())
    else:
        write_json(path, current)
    pending = [job for job in jobs if not (output / "shards" / f"{job.stem}.json").exists()]
    print(f"{counts} {len(pending)}/{len(jobs)} pending shards", flush=True)
    began = time.perf_counter()
    total = counts["episodes"] - sum(len(job.seeds) for job in pending)
    setup(root, output, designs, scenarios, zone_design)
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("fork")) as pool:
        futures = {pool.submit(replay, job): job for job in pending}
        for index, future in enumerate(as_completed(futures), 1):
            try:
                stem, number, fallbacks = future.result()
            except Exception as exc:
                write_json(output / "failure.json", dict(job=futures[future].stem, error=repr(exc)))
                raise
            total += number
            if fallbacks or index % 25 == 0 or index == len(futures):
                print(f"{total}/{counts['episodes']} in {time.perf_counter()-began:.1f}s | {stem} | fallbacks {fallbacks}",
                      flush=True)
    write_json(output / "closed_execution.json", dict(**counts, workers=workers, wall_s=time.perf_counter()-began))


def timing(root, output, designs, scenarios):
    rows = []
    scenario = scenarios["eight-2B"]
    k0 = int(scenario.detail["peak_indices"][0]) - 160
    for mode, method in product(MODES, ("JacBlock-Diag", rank3.RANK3, rank3.RANK3 + "+Shift")):
        record = next(row for key, row in designs.items() if key[:2] == ("franka", mode))
        case = assemble_case(root, record)
        job = base.Job(scenario.name, mode, case.seed, .005, method, base.KAPPA, ())
        ctl = controller(case, output, scenario, job)
        times, failures = [], []
        for j in range(k0, k0 + 320):
            started = time.perf_counter()
            try:
                ctl.compute_control(scenario.refs[j], scenario.refs[j:j + 6])
            except RuntimeError as exc:
                failures.append(dict(reference_step=j, error=str(exc)))
                ctl.reset()
                continue
            elapsed = 1000 * (time.perf_counter() - started)
            if j >= k0 + 20:
                times.append([*ctl.diag["timing_ms"][:3], elapsed])
        ms = np.asarray(times)
        combined = ms[:, 1] + ms[:, 2]
        rows.append(dict(
            mode=mode, method=method, seed=case.seed, rollout_ms=float(ms[:, 0].mean()),
            qp_ms=float(combined.mean()), total_mean=float(ms[:, 3].mean()),
            total_sd=float(ms[:, 3].std(ddof=1)), p95=float(np.quantile(ms[:, 3], .95)),
            max_ms=float(ms[:, 3].max()), count=len(ms), at_least_2ms=int(sum(ms[:, 3] >= 2.)),
            failures=failures, times=times,
        ))
    write_json(output / "timing.json", rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--references", type=Path, required=True)
    parser.add_argument("--prior-walls", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=20)
    parser.add_argument("--latency-only", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    scenarios = {k: v for k, v in make_scenarios(args.references, args.prior_walls).items() if k != "1B"}
    all_designs = json.loads((args.root / "manifold_dare.json").read_text())
    designs = {(r["system"], r["mode"], r["seed"]): r for r in all_designs if r["selected"]}
    if args.latency_only:
        timing(args.root, args.output, designs, scenarios)
    else:
        zone_design = json.loads((args.output / "wall_design.json").read_text())
        run_grid(args.root, args.output, designs, scenarios, zone_design, args.workers)


if __name__ == "__main__":
    main()
