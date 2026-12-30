"""Run the requested paired falsification benchmark on archived frozen assets."""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from hashlib import sha256
import json
import multiprocessing as mp
from pathlib import Path
import platform
from time import perf_counter

import clarabel
import numpy as np
from scipy.special import ndtr
import torch

from run_benchmark import Case, NOISE_SEED, digest, verify_assets, write_json
from run_closed_loop import Panda, PendulumCoordinates, PENDULUM_SEEDS, step_matrices, wrap_angle
from scenarios import (
    CONST, DET, JAC, KAPPA, LQT, MODES, SF, SHIFT, TRAIN_SIGMA,
    braking_preflight, build_controller, franka_scenario, maximum_braking_envelope,
    nominal_controller, pendulum_scenario,
)
from stage2 import head_path

FRANKA_SEEDS = tuple(range(26112621, 26112631))
SLACK_THRESHOLD = 1e-6
METHODS = (LQT, DET, SF, CONST, JAC, SHIFT)
SCENARIOS = ("1A", "1B", "eight-2A", "eight-2B", "star-2A", "star-2B")
EXTRA_KAPPA = (1., 2., 2.5)

DATA = {}
CASES = {}
PANDA = None


@dataclass(frozen=True)
class Job:
    scenario: str
    mode: str
    sigma: float
    variant: str
    kappa: float
    seeds: tuple[int, ...]

    @property
    def key(self):
        return self.scenario, self.mode, self.sigma, self.variant, self.kappa

    @property
    def path_id(self):
        return (f"{self.scenario}__{self.mode}__{self.sigma:.3f}__{METHODS.index(self.variant)}"
                f"__{self.kappa:.4f}__{self.seeds[0]}-{self.seeds[-1]}")


def build_jobs():
    jobs = []
    for scenario in SCENARIOS:
        pendulum = scenario in ("1A","1B")
        seeds = PENDULUM_SEEDS if pendulum else FRANKA_SEEDS
        batch = 10 if pendulum else 2
        noise = {"1A":(.002,.003,.005), "1B":(0.,.002,.005)}.get(scenario,(.002,.005))
        for mode in MODES:
            for sigma in noise:
                variants = METHODS if sigma > TRAIN_SIGMA else METHODS[:-1]
                for variant in variants:
                    kappa = 0. if variant in (LQT,DET) else KAPPA
                    jobs.extend(Job(scenario, mode, sigma, variant, kappa, seeds[i:i+batch])
                                for i in range(0,len(seeds),batch))
    for scenario, modes in (("1A", MODES), ("eight-2A", ("control-lifted",)), ("eight-2B", ("control-lifted",))):
        seeds = PENDULUM_SEEDS if scenario == "1A" else FRANKA_SEEDS
        batch = 10 if scenario == "1A" else 2
        for mode in modes:
            for sigma in (.002,.005):
                variants = (CONST,JAC,SHIFT) if sigma > TRAIN_SIGMA else (CONST,JAC)
                for variant in variants:
                    for kappa in EXTRA_KAPPA:
                        jobs.extend(Job(scenario, mode, sigma, variant, kappa, seeds[i:i+batch])
                                    for i in range(0,len(seeds),batch))
    return jobs


def setup_worker(assets, cov_paths, scenarios, output):
    torch.set_num_threads(1)
    DATA.update(assets=assets, cov_paths=cov_paths, scenarios=scenarios, output=output)


def get_case(system, mode):
    global PANDA
    key = system, mode
    if key not in CASES:
        if system == "franka" and PANDA is None:
            PANDA = Panda()
        coordinates = PendulumCoordinates() if system == "pendulum" else PANDA.system
        case = Case(DATA["assets"][key], coordinates)
        constant = torch.load(DATA["cov_paths"][key], map_location="cpu", weights_only=True).double()
        assert constant.shape == (case.h,case.h)
        assert torch.linalg.eigvalsh(constant).min() > 0.
        CASES[key] = case, constant
    return CASES[key]


@torch.no_grad()
def episode(scenario, case, controller, job, seed, retain, fallback):
    steps = scenario.steps
    pendulum = scenario.system == "pendulum"
    refs = scenario.refs
    padded = np.concatenate((refs, np.repeat(refs[-1:], 4, axis=0)))
    noise = np.random.default_rng(np.random.SeedSequence([NOISE_SEED,seed])).standard_normal((steps,case.n))
    noise *= job.sigma
    states = np.empty_like(refs)
    states[0] = x = scenario.initial.copy()
    actions = np.empty((steps,case.m))
    if not pendulum:
        PANDA.restart(x)
        ee = np.empty((steps+1,3))
        ee[0] = PANDA.env.get_state()[:3]
    controller.reset()
    if fallback is not None:
        fallback.reset()
    status_count = Counter()
    failures = []
    slack_max = np.zeros(steps)
    slack_first = np.zeros(steps)
    timing = np.empty((steps,4))
    iterations = np.zeros(steps,dtype=int)
    predicted = np.full((steps, len(scenario.gamma)), np.nan)
    sigma_wall = np.full_like(predicted, np.nan)
    realized_z = np.full_like(predicted, np.nan)
    diag_sigma_wall_h = np.full_like(predicted, np.nan)
    sigma_wall_h = np.full_like(predicted, np.nan)
    Gamma = scenario.Gamma
    Gamma_squared = Gamma**2
    for k in range(steps):
        diag = None
        planned_refs = padded[k:k+6]
        try:
            u = controller.compute_control(x, planned_refs)
            if job.variant != LQT:
                diag = controller.diag
                slack_max[k] = diag["slack"].max()
                slack_first[k] = diag["slack"][0].max()
                iterations[k] = diag["iterations"]
                timing[k] = diag["timing_ms"]
                status_count[diag["status"]] += 1
            else:
                t_rollout, _, t_total = controller.diag["timing"]
                timing[k] = t_rollout, 0., 0., t_total
        except RuntimeError as error:
            if fallback is None or not str(error).startswith(("Clarabel ","Inaccurate Clarabel")):
                raise
            failures.append(dict(step=k, error=str(error)))
            controller.reset()
            u = fallback.compute_control(x, planned_refs)
            timing[k] = np.nan

        assert np.isfinite(u).all() and np.all(np.abs(u) <= 1.)
        x_next = step_matrices(None if pendulum else PANDA, x, u, noise[k])
        if not np.isfinite(x_next).all():
            raise FloatingPointError(f"Nonfinite plant state in {job.path_id}, seed {seed}, step {k}")
        if diag is not None and diag["covariance"] is not None:
            cov = diag["covariance"]
            std = np.sqrt(np.maximum(np.sum((Gamma@cov[0])*Gamma,axis=1),1e-30))
            sigma_wall[k] = std
            predicted[k] = ndtr((Gamma @ diag["mean_1"]-scenario.gamma)/std)
            realized_z[k] = (Gamma @ (x_next-diag["mean_1"]))/std
            sigma_wall_h[k] = np.sqrt(np.maximum(np.sum((Gamma@cov[-1])*Gamma,axis=1),1e-30))
            diag_sigma_wall_h[k] = np.sqrt(np.maximum(Gamma_squared @ np.diag(cov[-1]),1e-30))
        states[k+1] = x = x_next
        actions[k] = u*case.limit
        if not pendulum:
            ee[k+1] = PANDA.env.get_state()[:3]

    if pendulum:
        physical = states[1:]*case.scale
        wrapped = wrap_angle(physical[:,0]-refs[1:,0]*case.scale[0])
        error = np.abs(wrapped)
    else:
        physical = states[1:]*case.scale + PANDA.center
        error = np.linalg.norm(ee[1:]-scenario.targets[1:],axis=1)
    depth = physical @ scenario.physical_Gamma.T - scenario.physical_gamma
    worst = np.maximum(depth.max(axis=1),0.)
    # All rows are measured in radians or linearized Cartesian depth.
    violated = worst > 1e-12
    boundary = scenario.boundary
    interior = scenario.interior
    input_cost = float(.1*np.square(actions).sum())
    metrics = dict(
        scenario=scenario.name, mode=case.mode, sigma=job.sigma, variant=job.variant, kappa=job.kappa,
        seed=seed, checkpoint_seed=case.seed, steps=steps,
        noise_sha256=sha256(noise.tobytes()).hexdigest(),
        step_violation_pct=float(100*violated.mean()), episode_violation=bool(violated.any()),
        boundary_violation_pct=float(100*violated[boundary].mean()) if boundary.any() else None,
        boundary_steps=int(boundary.sum()), interior_steps=int(interior.sum()),
        max_violation=float(worst.max()), rmse=float(np.sqrt(np.mean(error**2))),
        interior_rmse=float(np.sqrt(np.mean(error[interior]**2))) if interior.any() else None,
        input_cost=input_cost, qp_failures=len(failures), failures=failures,
        qp_solved=status_count["Solved"], qp_almost_solved=status_count["AlmostSolved"],
        slack_activation_pct=float(100*np.mean(slack_max > SLACK_THRESHOLD)),
        first_slack_activation_pct=float(100*np.mean(slack_first > SLACK_THRESHOLD)),
        slack_max=float(slack_max.max()), saturation_pct=float(100*np.mean(np.abs(actions) >= case.limit)),
        mean_ms=float(np.nanmean(timing[:,3])), p95_ms=float(np.nanquantile(timing[:,3], .95)),
        iterations_mean=float(iterations.mean()), iterations_max=int(iterations.max()),
    )
    if np.any(np.isfinite(predicted)):
        subset = boundary if boundary.any() else np.ones(steps,dtype=bool)
        metrics.update(
            predicted_face_risk_mean_pct=float(100*np.nanmean(predicted[subset])),
            projected_error_rms_sigma=float(np.sqrt(np.nanmean(realized_z[subset]**2))),
            face_residual_exceeds_kappa_pct=float(100*np.mean(realized_z[subset] > job.kappa)),
            directional_std0_mean=float(np.nanmean(sigma_wall[subset])),
            directional_stdH_mean=float(np.nanmean(sigma_wall_h[subset])),
            offdiag_std_relative_change_H_pct=float(
                100*np.nanmean(np.abs(sigma_wall_h[subset]/diag_sigma_wall_h[subset]-1))),
        )
    traces = {}
    if retain:
        traces = dict(states=states, actions=actions, depths=depth, errors=error, slack=slack_max,
                      timing_ms=timing, references=refs, boundary=boundary, interior=interior,
                      first_face_sigma=sigma_wall, terminal_face_sigma=sigma_wall_h,
                      terminal_diagonal_only_sigma=diag_sigma_wall_h,
                      predicted_risk=predicted, directional_standardized_error=realized_z)
        if not pendulum:
            traces.update(ee=ee, targets=scenario.targets)
    return metrics, traces


def run_job(job):
    began = perf_counter()
    scenario = DATA["scenarios"][job.scenario]
    case, const = get_case(scenario.system,job.mode)
    ctl = build_controller(case,const,scenario,job.variant,job.sigma,job.kappa)
    fallback = nominal_controller(case) if job.variant != LQT else None
    path = DATA["output"]/"shards"/job.path_id
    seeds = PENDULUM_SEEDS if scenario.system == "pendulum" else FRANKA_SEEDS
    metrics = []
    for seed in job.seeds:
        row, trace = episode(scenario, case, ctl, job, seed, seed == seeds[0], fallback)
        metrics.append(row)
        if trace:
            file = Path(str(path)+".npz")
            tmp = Path(str(file)+".tmp")
            with tmp.open("wb") as writer:
                np.savez_compressed(writer, **trace)
            tmp.replace(file)
    failures = sum(row["qp_failures"] for row in metrics)
    wall_s = perf_counter()-began
    write_json(Path(str(path)+".json"),dict(episodes=metrics,wall_s=wall_s))
    return job.path_id, len(metrics), failures, wall_s


def make_scenarios(assets, prior, output):
    pending = output/"braking_preflight.json"
    if not pending.is_file():
        cases = [Case(v,PendulumCoordinates()) for (s,_),v in assets.items() if s=="pendulum"]
        velocity, rows, separates = braking_preflight(cases)
        write_json(pending,dict(velocity=velocity,separates=separates,rows=rows))
    write_json(output/"max_braking_bound.json",maximum_braking_envelope())
    velocity = json.loads(pending.read_text())["velocity"]
    scenario = {name:pendulum_scenario(name,velocity) for name in ("1A","1B")}
    panda = Panda()
    try:
        with np.load(prior/"references.npz") as f:
            for task in ("eight","star"):
                for wall in ("2A","2B"):
                    key = f"{task}-{wall}"
                    scenario[key] = franka_scenario(task,wall,*(f[f"{task}_{s}"] for s in
                                                                ("references","targets","ik_positions")),panda)
    finally:
        panda.close()
    write_json(output/"scenarios.json", {key:s.detail for key,s in scenario.items()})
    return scenario


@torch.no_grad()
def latency_benchmark(scenarios):
    scenario = scenarios["eight-2A"]
    refs = scenario.refs
    times = []
    for mode in MODES:
        case, constant = get_case("franka",mode)
        for variant in (LQT,SF,JAC):
            controller = build_controller(case,constant,scenario,variant,.002,0. if variant==LQT else KAPPA)
            rows = []
            for trial, k in enumerate(np.r_[np.linspace(0,2995,20,dtype=int), np.linspace(0,2995,300,dtype=int)]):
                start = perf_counter()
                controller.compute_control(refs[k], refs[k:k+6])
                actual_total = (perf_counter()-start)*1000
                if trial < 20:
                    continue
                if variant == LQT:
                    first, backward, _ = controller.diag["timing"]
                    times_ms = first,0.,0.,actual_total
                    other = backward
                else:
                    times_ms = (*controller.diag["timing_ms"][:3],actual_total)
                    other = controller.diag.get("nominal_ms",0.) - (
                        controller.nominal.diag["timing"][0] if variant == SF else 0.)
                rows.append([*times_ms,other])
            times.append(dict(mode=mode,variant=variant,timing_ms=rows))
    return times


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prior",type=Path,required=True)
    parser.add_argument("--gate",type=Path,required=True)
    parser.add_argument("--heads",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--workers",type=int,default=20)
    parser.add_argument("--latency-only",action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    args.output.mkdir(parents=True,exist_ok=True)
    (args.output/"shards").mkdir(exist_ok=True)
    design = args.gate/"local_physics.json"
    assets = verify_assets(design,args.prior)
    scenarios = make_scenarios(assets,args.prior,args.output)
    cov_paths = {key:head_path(args.heads,*key,"Const-Cov",row["checkpoint_seed"])/"head.pt"
                 for key,row in assets.items()}
    if args.latency_only:
        setup_worker(assets,cov_paths,scenarios,args.output)
        try:
            write_json(args.output/"microbenchmark.json",latency_benchmark(scenarios))
        finally:
            if PANDA is not None:
                PANDA.close()
        return
    jobs = build_jobs()
    n_episodes = sum(len(job.seeds) for job in jobs)
    config = dict(
        design=str(design), design_sha256=digest(design), references_sha256=digest(args.prior/"references.npz"),
        episodes=n_episodes, steps=sum(len(job.seeds)*scenarios[job.scenario].steps for job in jobs),
        kappa=KAPPA, train_sigma=TRAIN_SIGMA, rho1=10000., rho2=100000., slack_active_threshold=SLACK_THRESHOLD,
        software=dict(python=platform.python_version(),torch=torch.__version__,numpy=np.__version__,clarabel=clarabel.__version__),
        seeds=dict(noise=NOISE_SEED,pendulum=PENDULUM_SEEDS,franka=FRANKA_SEEDS),
        model_assets=[dict(system=s,mode=m,seed=a["checkpoint_seed"],Q_n=a["Q_n"],R_n=a["R_n"],**a["weights"],
                           const_head_path=str(cov_paths[(s,m)]),const_head_sha256=digest(cov_paths[(s,m)]))
                      for (s,m),a in assets.items()],
    )
    metadata = args.output/"config.json"
    if metadata.is_file():
        assert json.loads(metadata.read_text()) == json.loads(json.dumps(config))
    else:
        write_json(metadata,config)
    pending = [job for job in jobs if not (args.output/"shards"/(job.path_id+".json")).is_file()]
    count = n_episodes-sum(len(job.seeds) for job in pending)
    print(f"Grid: {n_episodes} episodes, {config['steps']} steps, {len(jobs)} shards, {count} saved",flush=True)
    started = perf_counter()
    total_failures = 0
    if pending:
        process = mp.get_context("fork")
        with ProcessPoolExecutor(max_workers=args.workers,mp_context=process,initializer=setup_worker,
                                 initargs=(assets,cov_paths,scenarios,args.output)) as pool:
            for i,future in enumerate(as_completed([pool.submit(run_job,job) for job in pending]),1):
                stem, n, failures, seconds = future.result()
                count += n
                total_failures += failures
                if i%20==0 or i==len(pending) or failures:
                    print(f"{count}/{n_episodes} episodes, {perf_counter()-started:.1f}s | "
                          f"{stem} {seconds:.2f}s, {failures} QP fallbacks",flush=True)
    suite_s = perf_counter()-started
    setup_worker(assets,cov_paths,scenarios,args.output)
    latency_start = perf_counter()
    try:
        write_json(args.output/"microbenchmark.json",latency_benchmark(scenarios))
    finally:
        if PANDA is not None:
            PANDA.close()
    execution = dict(episodes=count,steps=config["steps"],closures_wall_s=suite_s,workers=args.workers,
                     latency_wall_s=perf_counter()-latency_start,qp_fallbacks_this_run=total_failures)
    write_json(args.output/"execution.json",execution)
    print(execution,flush=True)


if __name__ == "__main__":
    main()

