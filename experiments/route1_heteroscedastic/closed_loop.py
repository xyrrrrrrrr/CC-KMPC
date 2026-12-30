"""Paired Route 1 H=5 tracking, braking, safety--accuracy, and latency tests."""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from hashlib import sha256
from itertools import product
import json
import multiprocessing as mp
from pathlib import Path
import platform
from time import perf_counter

import clarabel
import numpy as np
from scipy.special import ndtr
import torch

from run_benchmark import NOISE_SEED, digest
from run_cc_kmpc import FRANKA_SEEDS, SLACK_THRESHOLD
from run_closed_loop import PENDULUM_SEEDS, wrap_angle
from scenarios import KAPPA, Scenario
from stage1 import MODES, write_json

from experiments.rep_verification.data import coordinate_maps
from experiments.route1_heteroscedastic import pendulum
from experiments.route1_heteroscedastic.control import (
    Case, DETERMINISTIC, Route1KMPC, SCENARIOS, SHIFTS, assemble_case, design_models, make_scenarios, save_design,
)
from experiments.route1_heteroscedastic.make_data import BACKGROUNDS, CHANNEL_SEED, DRAW_DIM
from experiments.route1_heteroscedastic.panda_noise import DisturbedPanda
from experiments.route1_heteroscedastic.train import HEADS


METHODS = (DETERMINISTIC, *HEADS, *SHIFTS)
KAPPA_GRID = (1., KAPPA, 2., 2.5)
FRONTIER_CASES = (
    ("1A", "bilinear"), ("1A", "control-lifted"),
    ("eight-2A", "control-lifted"), ("eight-2B", "control-lifted"), ("star-2B", "control-lifted"),
)
REPLICATION_SCENARIOS = ("1A", "eight-2B")
WORKER = {}
LOADED = {}
PANDA = None


@dataclass(frozen=True)
class Job:
    scenario: str
    mode: str
    model_seed: int
    sigma: float
    method: str
    kappa: float
    seeds: tuple[int, ...]

    @property
    def stem(self) -> str:
        return (f"{self.scenario}__{self.mode}__{self.model_seed}__{self.sigma:g}"
                f"__{self.method}__{self.kappa:g}__{self.seeds[0]}-{self.seeds[-1]}")


def jobs_for(scenarios: dict, designs: dict, smoke: bool) -> list[Job]:
    jobs = []
    for name, mode in product(SCENARIOS, MODES):
        scenario = scenarios[name]
        pend = scenario.system == "pendulum"
        seeds = PENDULUM_SEEDS if pend else FRANKA_SEEDS
        shard = 20 if pend else 2
        if smoke:
            seeds = seeds[:1]
        for (system, design_mode, model_seed), record in designs.items():
            if (system, design_mode) != (scenario.system, mode):
                continue
            if not record["selected"] and name not in REPLICATION_SCENARIOS:
                continue
            for sigma in BACKGROUNDS:
                methods = METHODS if sigma == BACKGROUNDS[-1] else METHODS[:-len(SHIFTS)]
                for method in methods:
                    if method == DETERMINISTIC:
                        strengths = (0.,)
                    elif record["selected"] and (name, mode) in FRONTIER_CASES and not smoke:
                        strengths = KAPPA_GRID
                    else:
                        strengths = (KAPPA,)
                    for kappa in strengths:
                        jobs.extend(Job(name, mode, model_seed, sigma, method, kappa, seeds[i:i+shard])
                                    for i in range(0, len(seeds), shard))
    return jobs


def paired_draws(system: str, seed: int, steps: int) -> np.ndarray:
    n = len(coordinate_maps(system)[1])
    background = np.random.default_rng(np.random.SeedSequence([NOISE_SEED, seed])).standard_normal((steps, n))
    channel = np.random.default_rng(np.random.SeedSequence([CHANNEL_SEED, seed])).standard_normal(
        (steps, DRAW_DIM[system] - n)
    )
    return np.concatenate((channel, background), axis=-1)


def setup(root: Path, output: Path, designs: dict, scenarios: dict, smoke: bool) -> None:
    torch.set_num_threads(1)
    WORKER.update(root=root, output=output, designs=designs, scenarios=scenarios, smoke=smoke)


def worker_case(system: str, mode: str, seed: int) -> Case:
    key = (system, mode, seed)
    if key not in LOADED:
        LOADED[key] = assemble_case(WORKER["root"], WORKER["designs"][key])
    return LOADED[key]


@torch.no_grad()
def episode(
    scenario: Scenario, case: Case, control: Route1KMPC, job: Job, seed: int, retain: bool, limit_steps: int | None,
) -> tuple[dict, dict]:
    steps = scenario.steps if limit_steps is None else min(scenario.steps, limit_steps)
    h, n, m = control.H, case.model.n, case.model.m
    center, scale, limit = coordinate_maps(scenario.system)
    padded = np.concatenate((scenario.refs, np.repeat(scenario.refs[-1:], h - 1, axis=0)))
    draws = paired_draws(scenario.system, seed, steps)
    pend = scenario.system == "pendulum"
    states, actions = np.empty((steps + 1, n)), np.empty((steps, m))
    states[0] = x = scenario.initial.copy()
    control.reset()
    if not pend:
        PANDA.restart(x)
        ee = np.empty((steps + 1, 3))
        ee[0] = PANDA.end_effector()
    timing = np.full((steps, 4), np.nan)
    slack = np.full((steps, 2), np.nan)
    forecast_stats = np.full((steps, 4), np.nan)
    status = Counter()
    failures = []
    gamma = scenario.Gamma
    for i, innovation in enumerate(draws):
        refs = padded[i:i+h+1]
        diag = None
        try:
            u = control.compute_control(x, refs)
            diag = control.diag
            timing[i] = diag["timing_ms"]
            slack[i] = diag["slack"].max(), diag["slack"][0].max()
            status[diag["status"]] += 1
        except RuntimeError as error:
            if not str(error).startswith(("Clarabel ", "Inaccurate Clarabel")):
                raise
            failures.append(dict(step=i, error=str(error)))
            control.reset()
            u = case.static(x, refs[0])
        if not np.isfinite(u).all() or np.any(np.abs(u) > 1.):
            raise FloatingPointError(f"Invalid applied command in {job.stem} seed={seed}, step={i}")
        if pend:
            x = pendulum.step(x, u, innovation[0], innovation[1:], job.sigma)
        else:
            x = PANDA.disturbed_step(u, innovation, job.sigma)
            ee[i + 1] = PANDA.end_effector()
        if not np.isfinite(x).all():
            raise FloatingPointError(f"Nonfinite state in {job.stem}, seed={seed}, step={i}")
        states[i + 1], actions[i] = x, u * limit
        if diag is not None and diag["covariance"] is not None:
            sigma_face = np.sqrt(np.maximum(np.sum((gamma @ diag["covariance"][0]) * gamma, axis=1), 1e-30))
            center_face = gamma @ diag["mean_1"]
            predicted = ndtr((center_face - scenario.gamma) / sigma_face)
            z_face = (gamma @ x - center_face) / sigma_face
            actual = gamma @ x > scenario.gamma
            forecast_stats[i] = np.mean(predicted), np.mean(z_face**2), np.mean(z_face > job.kappa), np.mean((predicted - actual)**2)

    physical = states[1:] * scale + center
    norm_error = states[1:] - scenario.refs[1:steps+1]
    if pend:
        raw_theta = norm_error[:, 0] * scale[0]
        norm_error[:, 0] = wrap_angle(raw_theta) / scale[0]
        track_error = np.abs(norm_error[:, 0] * scale[0])
        left_upright = bool(np.any(np.abs(physical[:, 0]) > np.pi / 2))
    else:
        track_error = np.linalg.norm(ee[1:] - scenario.targets[1:steps+1], axis=1)
        raw_theta, left_upright = None, None
    depth = physical @ scenario.physical_Gamma.T - scenario.physical_gamma
    worst = np.maximum(depth.max(axis=1), 0.)
    violation = worst > 1e-12
    boundary, interior = scenario.boundary[:steps], scenario.interior[:steps]
    inside = np.any(interior)
    eligible_forecast = np.isfinite(forecast_stats[:, 0])
    active_forecast = (boundary if boundary.any() else np.ones(steps, dtype=bool)) & eligible_forecast
    input_cost = float(.1 * np.square(actions).sum())
    errors = np.square(track_error)
    sums = dict(
        scenario=scenario.name, system=scenario.system, mode=case.mode, model_seed=case.seed,
        episode_seed=seed, sigma=job.sigma, method=job.method, kappa=job.kappa, steps=steps,
        innovation_sha256=sha256(draws.tobytes()).hexdigest(),
        violations=int(np.count_nonzero(violation)), boundary_violations=int(np.count_nonzero(violation & boundary)),
        step_violation_pct=float(100 * violation.mean()), episode_violation=bool(violation.any()),
        positive_wall_violation_pct=float(100 * (depth[:, 0] > 1e-12).mean()),
        negative_wall_violation_pct=float(100 * (depth[:, 1] > 1e-12).mean()) if pend and depth.shape[1] > 1 else None,
        boundary_steps=int(boundary.sum()), interior_steps=int(interior.sum()),
        boundary_violation_pct=float(100 * violation[boundary].mean()) if boundary.any() else None,
        max_violation=float(worst.max()), mean_positive_depth=float(worst[violation].mean()) if violation.any() else 0.,
        rmse=float(np.sqrt(errors.mean())), interior_rmse=float(np.sqrt(errors[interior].mean())) if inside else None,
        max_error=float(track_error.max()), left_upright=left_upright,
        raw_angle_rmse=float(np.sqrt(np.mean(raw_theta**2))) if pend else None,
        input_cost=input_cost, state_cost=float(np.einsum("ti,ij,tj->", norm_error, case.q, norm_error)),
        qp_solved=status["Solved"], qp_almost_solved=status["AlmostSolved"],
        qp_failures=len(failures), failures=failures, saturation_pct=float(100 * (np.abs(actions) >= limit).mean()),
        slack_activation_pct=float(100 * (slack[:, 0] > SLACK_THRESHOLD).mean()),
        first_slack_activation_pct=float(100 * (slack[:, 1] > SLACK_THRESHOLD).mean()),
        slack_max=float(np.nanmax(slack)) if len(failures) < steps else None,
        typical_ms=float(np.nanmedian(timing[:, 3])) if len(failures) < steps else None,
        max_ms=float(np.nanmax(timing[:, 3])) if len(failures) < steps else None,
    )
    if active_forecast.any():
        values = forecast_stats[active_forecast].mean(0)
        sums.update(predicted_face_risk_pct=float(100 * values[0]), face_z_rms=float(np.sqrt(values[1])),
                    face_tail_pct=float(100 * values[2]), face_brier=float(values[3]))
    sums["total_cost"] = sums["input_cost"] + sums["state_cost"]
    traces = {}
    if retain:
        traces.update(states=states, actions=actions, depth=depth, error=track_error, slack=slack,
                      timing_ms=timing, boundary=boundary, interior=interior, forecast_stats=forecast_stats)
        if not pend:
            traces.update(ee=ee)
    return sums, traces


def run_job(job: Job) -> tuple[str, int, int]:
    global PANDA
    scenario = WORKER["scenarios"][job.scenario]
    if scenario.system == "franka" and PANDA is None:
        PANDA = DisturbedPanda()
    case = worker_case(scenario.system, job.mode, job.model_seed)
    control = case.controller(scenario, job.method, job.sigma, job.kappa)
    save_trace = (WORKER["designs"][scenario.system, job.mode, job.model_seed]["selected"]
                  and job.kappa in (0., KAPPA)
                  and job.seeds[0] in (PENDULUM_SEEDS[0], FRANKA_SEEDS[0]))
    path = WORKER["output"] / "closed_shards" / job.stem
    began = perf_counter()
    rows = []
    for i, seed in enumerate(job.seeds):
        row, trace = episode(scenario, case, control, job, seed, save_trace and i == 0, 55 if WORKER["smoke"] else None)
        rows.append(row)
        if trace:
            temporary = Path(f"{path}.tmp.npz")
            np.savez_compressed(temporary, **trace)
            temporary.replace(Path(f"{path}.npz"))
    write_json(Path(f"{path}.json"), dict(rows=rows, wall_s=perf_counter()-began))
    return job.stem, len(rows), sum(row["qp_failures"] for row in rows)


def benchmark(scenarios: dict, designs: dict, output: Path) -> None:
    """Measure each controller on one contiguous window around an active reference."""
    rows = []
    for (system, mode, seed), row in designs.items():
        if not row["selected"]:
            continue
        case = worker_case(system, mode, seed)
        scenario = scenarios["1A" if system == "pendulum" else "eight-2B"]
        for method in METHODS:
            sigma = BACKGROUNDS[-1]
            kappa = 0. if method == DETERMINISTIC else KAPPA
            control = case.controller(scenario, method, sigma, kappa)
            first = (PENDULUM_SEEDS if system == "pendulum" else FRANKA_SEEDS)[:1]
            saved = next((output / "closed_shards").glob(
                f"{Job(scenario.name, mode, seed, sigma, method, kappa, first).stem.rsplit('-', 1)[0]}-*.npz"
            ), None)
            if saved is not None:
                with np.load(saved) as traces:
                    states = traces["states"]
            else:
                states = scenario.refs
            start = 0 if system == "pendulum" else int(scenario.detail["peak_indices"][0]) - 160
            indices = (np.arange(320) + start) % (len(states) - 1)
            refs = np.concatenate((scenario.refs, np.repeat(scenario.refs[-1:], control.H - 1, axis=0)))
            timings = []
            for i, j in enumerate(indices):
                if j == 0:
                    control.reset()
                began = perf_counter()
                control.compute_control(states[j], refs[j:j+control.H+1])
                total = (perf_counter() - began) * 1000
                if i >= 20:
                    timings.append([*control.diag["timing_ms"][:3], total])
            rows.append(dict(system=system, mode=mode, model_seed=seed, method=method,
                             source=str(saved) if saved is not None else "reference", timing_ms=timings))
    write_json(output / "microbenchmark.json", rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--references", type=Path, required=True)
    parser.add_argument("--dare", type=Path, required=True)
    parser.add_argument("--prior-walls", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=20)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--latency-only", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    out = args.output / "preflight" if args.smoke else args.output
    (out / "closed_shards").mkdir(parents=True, exist_ok=True)
    scenarios = make_scenarios(args.references, args.prior_walls)
    designs = design_models(args.output, args.dare, scenarios)
    save_design(out, scenarios, designs)
    setup(args.output, out, designs, scenarios, args.smoke)
    if args.latency_only:
        benchmark(scenarios, designs, out)
        return

    jobs = jobs_for(scenarios, designs, args.smoke)
    counts = sum(len(job.seeds) for job in jobs)
    total_steps = sum(len(job.seeds) * (55 if args.smoke else scenarios[job.scenario].steps) for job in jobs)
    assert len({job.stem for job in jobs}) == len(jobs)
    manifest = dict(
        episodes=counts, steps=total_steps, jobs=[job.stem for job in jobs], sigma=BACKGROUNDS, horizon=5,
        rho1=1e4, rho2=1e5, slack_threshold=SLACK_THRESHOLD, kappa=KAPPA_GRID,
        seeds=dict(training=sorted(set(row["seed"] for row in designs.values())),
                   pendulum=PENDULUM_SEEDS, franka=FRANKA_SEEDS, channel=CHANNEL_SEED, background=NOISE_SEED),
        frontier_cases=FRONTIER_CASES, replication_scenarios=REPLICATION_SCENARIOS,
        references_sha256=digest(args.references), old_dare_sha256=digest(args.dare),
        new_stage1_sha256=[row["stage1_sha256"] for row in designs.values()],
        new_stage2_sha256=[[head["sha256"] for head in row["heads"].values()] for row in designs.values()],
        software=dict(python=platform.python_version(), scipy=__import__("scipy").__version__,
                      numpy=np.__version__, torch=torch.__version__, clarabel=clarabel.__version__),
    )
    config = out / "closed_config.json"
    if config.is_file():
        assert json.loads(config.read_text()) == json.loads(json.dumps(manifest)), config
    else:
        write_json(config, manifest)
    paths = out / "closed_shards"
    pending = [job for job in jobs if not (paths / f"{job.stem}.json").is_file()]
    completed = counts - sum(len(job.seeds) for job in pending)
    print(f"{counts} episodes, {total_steps} steps, {len(pending)}/{len(jobs)} pending shards", flush=True)
    began = perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=mp.get_context("fork")) as pool:
        dispatched = {pool.submit(run_job, job): job for job in pending}
        for i, finished in enumerate(as_completed(dispatched), 1):
            job = dispatched[finished]
            try:
                stem, size, failures = finished.result()
            except Exception as error:
                write_json(out / f"failure_{job.stem}.json", dict(shard=job.stem, error=repr(error)))
                raise
            completed += size
            if failures or i % 30 == 0 or i == len(dispatched):
                print(f"{completed}/{counts} after {perf_counter()-began:.1f}s | {stem} | "
                      f"QP fallbacks in shard {failures}", flush=True)
    write_json(out / "closed_execution.json",
               dict(episodes=completed, steps=total_steps, wall_s=perf_counter()-began, workers=args.workers))


if __name__ == "__main__":
    main()
