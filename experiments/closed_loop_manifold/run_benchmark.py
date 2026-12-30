"""Paired noisy closed-loop benchmark using the saved manifold Step 0 design."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from hashlib import sha256
import json
import multiprocessing as mp
import os
from pathlib import Path
import platform
from time import perf_counter

import numpy as np
import scipy
import torch

from run_closed_loop import (
    CautiousLQTController, FRANKA_SEEDS, FRANKA_STEPS, HORIZON, MODES, PENDULUM_SEEDS,
    PENDULUM_STEPS, Panda, PendulumCoordinates, initial_state, load_model,
    normalized_cost_matrices, step_matrices, wrap_angle,
)
from stage2 import head_factory

PHYS = "Phys-LQR"
NOMINAL = "Nominal-LQT"
QUADRATIC = "Cautious-R"
FULL = "Cautious-Full"
SHIFT = "Cautious-Full+Shift"
BASE = (PHYS, NOMINAL, QUADRATIC, FULL)
TRAIN_SIGMA = .002
NOISE_SEED = 2026120318
CASES = {}
PANDA = None
ASSETS = {}
REFERENCES = {}
OUTPUT = None


@dataclass(frozen=True)
class Job:
    task: str
    mode: str
    sigma: float
    variant: str
    rollout: str
    seeds: tuple[int, ...]

    @property
    def system(self):
        return "pendulum" if self.task == "pendulum" else "franka"

    @property
    def stem(self):
        return (f"{self.task}__{self.mode}__{self.sigma:.3f}__{self.variant}"
                f"__{self.rollout}__{self.seeds[0]}-{self.seeds[-1]}")


class Case:
    def __init__(self, record, coordinates):
        self.system, self.mode, self.seed = (record[k] for k in ("system", "mode", "checkpoint_seed"))
        paths = record["weights"]
        self.model = load_model(Path(paths["stage1_path"]).parent, self.system, self.mode,
                                torch.device("cpu")).double()
        self.head = head_factory(self.model, "JacBlock-Diag").double()
        self.head.load_state_dict(torch.load(paths["stage2_path"], map_location="cpu", weights_only=True))
        self.head.eval().requires_grad_(False)
        self.n, self.m, self.h = self.model.n, self.model.m, self.model.h
        self.q, self.r, self.p, self.k = (
            np.asarray(record[k]) for k in ("Q_n", "R_n", "P_x", "K_x")
        )
        self.scale, self.limit = coordinates.scale, coordinates.limit
        self.q_physical, self.r_physical, q, r, _ = normalized_cost_matrices(
            coordinates, {}, self.mode, .1
        )
        np.testing.assert_array_equal(self.q, q)
        np.testing.assert_array_equal(self.r, r)
        if self.system == "pendulum":
            self.lo, self.hi = -np.ones(self.n), np.ones(self.n)
        else:
            env = coordinates.env
            self.lo = coordinates.norm(np.r_[env.joint_low, env.joint_vel_low])
            self.hi = coordinates.norm(np.r_[env.joint_high, env.joint_vel_high])
        assert self.p.shape == (self.n, self.n) and self.k.shape == (self.m, self.n)
        self.terminal = np.zeros((self.h, self.h))
        self.terminal[:self.n, :self.n] = self.p
        self.warm_gain = np.zeros((self.m, self.h))
        self.warm_gain[:, :self.n] = self.k

    def controller(self, job):
        if job.variant == PHYS:
            return None
        shift = (job.sigma**2 - TRAIN_SIGMA**2) * np.eye(self.n) if job.variant == SHIFT else None
        if shift is not None:
            assert job.sigma > TRAIN_SIGMA
        return CautiousLQTController(
            self.model, self.head, self.q, self.r, self.terminal, self.lo, self.hi,
            horizon=HORIZON, initial_gain=self.warm_gain, kappa_safe=0.,
            jacobian_rollout_mode=job.rollout, delta_sigma_v=shift,
            project_reference=False, enable_cautious_cov=job.variant in (QUADRATIC, FULL, SHIFT),
            enable_linear_cautious=job.variant in (FULL, SHIFT),
        )

    def static_action(self, x, reference):
        gain = self.model.gain(torch.from_numpy(x)).numpy() if self.mode == "control-lifted" else 1.
        return np.clip((self.k @ (x - reference)) / gain, -1., 1.)


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def init_worker(assets, references, output):
    global ASSETS, REFERENCES, OUTPUT
    torch.set_num_threads(1)
    ASSETS, REFERENCES, OUTPUT = assets, references, output


def load_case(system, mode):
    global PANDA
    key = system, mode
    if key not in CASES:
        if system == "franka" and PANDA is None:
            PANDA = Panda()
        coordinate_system = PANDA.system if system == "franka" else PendulumCoordinates()
        CASES[key] = Case(ASSETS[key], coordinate_system)
    return CASES[key]


@torch.no_grad()
def simulate(job, case, ctl, seed):
    is_pendulum = job.system == "pendulum"
    steps = PENDULUM_STEPS if is_pendulum else FRANKA_STEPS
    if is_pendulum:
        refs, targets = np.zeros((steps + 1, case.n)), None
    else:
        refs, targets = REFERENCES[job.task]
    padded = np.concatenate((refs, np.repeat(refs[-1:], HORIZON - 1, axis=0)))
    noise = np.random.default_rng(np.random.SeedSequence([NOISE_SEED, seed])).standard_normal((steps, case.n))
    noise *= job.sigma
    x = initial_state(case.system, seed, refs)
    states = np.full((steps + 1, case.n), np.nan)
    states[0] = x
    actions = np.full((steps, case.m), np.nan)
    timing = np.full((steps, 3), np.nan)
    if not is_pendulum:
        PANDA.restart(x)
        ee = np.full((steps + 1, 3), np.nan)
        ee[0] = PANDA.env.get_state()[:3]
    diagnostic = ctl is not None
    matched = job.variant in (FULL, SHIFT) and job.sigma in (.002, .005) and job.rollout == "closed_loop"
    if diagnostic:
        ctl.reset()
        assert not ctl.u_warm.any() and np.array_equal(ctl.K_warm[0], case.warm_gain)
        cov_trace = np.full(steps, np.nan)
        adj_trace = np.full(steps, np.nan)
        rho_r = np.full((steps, HORIZON - 1), np.nan)
        rho_q = np.full_like(rho_r, np.nan)
    if matched:
        nominal_actions = np.full_like(actions, np.nan)
    failure, count = None, 0
    for k in range(steps):
        try:
            if ctl is None:
                started = perf_counter()
                u = case.static_action(x, refs[k])
                timing[k, 2] = (perf_counter() - started) * 1000
            else:
                u = ctl.compute_control(x, padded[k:k+HORIZON+1], compare_nominal=matched)
                timing[k] = ctl.diag["timing"]
                cov_trace[k], adj_trace[k] = ctl.diag["trace"], ctl.diag["adj"]
                rho_r[k], rho_q[k] = ctl.diag["ratios"][1:], ctl.diag["q_ratios"][1:]
                if matched:
                    nominal_actions[k] = ctl.diag["matched_nominal"] * case.limit
            if not np.isfinite(u).all() or np.any(np.abs(u) > 1.):
                raise FloatingPointError("Invalid applied input")
            x = step_matrices(None if is_pendulum else PANDA, x, u, noise[k])
            if not np.isfinite(x).all():
                raise FloatingPointError("Nonfinite simulator state")
            states[k + 1] = x
            actions[k] = u * case.limit
            if not is_pendulum:
                ee[k + 1] = PANDA.env.get_state()[:3]
            count += 1
        except (RuntimeError, ValueError, FloatingPointError, np.linalg.LinAlgError) as exc:
            failure = f"step {k}: {type(exc).__name__}: {exc}"
            break
    error = (states[:count+1] - refs[:count+1]) * case.scale
    if is_pendulum:
        error[:, 0] = wrap_angle(error[:, 0])
    tracking_cost = float(np.einsum("bi,ij,bj->", error[:-1], case.q_physical, error[:-1]))
    input_cost = float(np.einsum("bi,ij,bj->", actions[:count], case.r_physical, actions[:count]))
    state_violations = np.any((states[:count+1] < case.lo) | (states[:count+1] > case.hi), axis=-1)
    row = dict(system=case.system, task=job.task, mode=job.mode, sigma=job.sigma,
               variant=job.variant, rollout=job.rollout, checkpoint_seed=case.seed,
               seed=seed, steps=count, completed=count == steps and failure is None, failure=failure,
               input_cost=input_cost, tracking_cost=tracking_cost, total_cost=tracking_cost + input_cost,
               mean_ms=float(timing[:count, 2].mean()) if count else None,
               p95_ms=float(np.quantile(timing[:count, 2], .95)) if count else None,
               saturation_rate=float(np.mean(np.abs(actions[:count]) >= case.limit)) if count else None,
               state_violation_rate=float(state_violations.mean()))
    trace = dict(states=states, actions=actions, timing_ms=timing)
    if is_pendulum:
        tail = float(np.mean(np.square(error[-20:]).sum(1))) if count >= 20 else None
        row.update(tail=tail, success=bool(row["completed"] and tail <= .01),
                   angle_rmse=float(np.sqrt(np.mean(error[1:, 0]**2))) if count else None)
    else:
        magnitudes = np.linalg.norm(ee[1:count+1] - targets[1:count+1], axis=1)
        row.update(rmse_m=float(np.sqrt(np.mean(magnitudes**2))) if count else None,
                   max_error_m=float(magnitudes.max()) if count else None,
                   start_error_m=float(np.linalg.norm(ee[0] - targets[0])))
        trace["ee"] = ee
    if diagnostic:
        trace.update(cov_trace=cov_trace, adj_trace=adj_trace, rho_R=rho_r, rho_q=rho_q)
    if matched:
        trace["nominal_actions"] = nominal_actions
    return row, trace


def run_job(job):
    started = perf_counter()
    case = load_case(job.system, job.mode)
    ctl = case.controller(job)
    metrics, traces = [], []
    for seed in job.seeds:
        row, trace = simulate(job, case, ctl, seed)
        metrics.append(row)
        traces.append(trace)
    keys = [*traces[0]]
    archive = {key: np.stack([trace[key] for trace in traces]) for key in keys}
    archive["seeds"] = np.asarray(job.seeds)
    destination = OUTPUT / "shards" / job.stem
    data_file = Path(str(destination) + ".npz")
    temporary = Path(str(destination) + ".npz.tmp")
    with temporary.open("wb") as file:
        np.savez_compressed(file, **archive)
    temporary.replace(data_file)
    wall_s = perf_counter() - started
    write_json(Path(str(destination) + ".json"), dict(episodes=metrics, wall_s=wall_s))
    return job.stem, len(metrics), sum(row["completed"] for row in metrics), wall_s


def experiment_grid(include_sigma003):
    jobs = []
    for task in ("pendulum", "eight", "star"):
        pendulum = task == "pendulum"
        sigmas = (0., .002, .003, .005) if pendulum or include_sigma003 else (0., .002, .005)
        seeds = PENDULUM_SEEDS if pendulum else FRANKA_SEEDS
        batch = 20 if pendulum else 1
        for sigma in sigmas:
            methods = [(v, "closed_loop") for v in BASE]
            if sigma == .005 or (pendulum and sigma == .003):
                methods.append((SHIFT, "closed_loop"))
            if pendulum and sigma == .005:
                methods.append((FULL, "open_loop"))
            for mode in MODES:
                for variant, rollout in methods:
                    for start in range(0, len(seeds), batch):
                        jobs.append(Job(task, mode, sigma, variant, rollout, seeds[start:start+batch]))
    return jobs


@torch.no_grad()
def microbenchmark():
    refs, _ = REFERENCES["eight"]
    rows = []
    for mode in MODES:
        case = load_case("franka", mode)
        for variant in (NOMINAL, FULL):
            ctl = case.controller(Job("eight", mode, .002, variant, "closed_loop", ()))
            for k in np.linspace(0, FRANKA_STEPS-HORIZON, 20).astype(int):
                ctl.compute_control(refs[k], refs[k:k+HORIZON+1])
            timing = np.empty((300, 3))
            for i, k in enumerate(np.linspace(0, FRANKA_STEPS-HORIZON, 300).astype(int)):
                ctl.compute_control(refs[k], refs[k:k+HORIZON+1])
                timing[i] = ctl.diag["timing"]
            rows.append(dict(mode=mode, variant=variant, timing_ms=timing.tolist()))
    return rows


def verify_assets(design, prior):
    records = json.loads(design.read_text(encoding="utf-8"))
    seed_info = json.loads((prior / "step0.json").read_text(encoding="utf-8"))["dare"]
    previous = {(d["system"], d["mode"]): d for d in seed_info}
    assets = {(d["system"], d["mode"]): d for d in records}
    assert len(records) == len(assets) == len(previous) == 4 and assets.keys() == previous.keys()
    for key, row in assets.items():
        assert row["checkpoint_seed"] == previous[key]["seed"] and row["dare_residual"] < 1e-7
        for stage in ("stage1", "stage2"):
            path, checksum = stage + "_path", stage + "_sha256"
            assert row["weights"][path] == previous[key][path]
            assert digest(row["weights"][path]) == row["weights"][checksum] == previous[key][checksum]
    return assets


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--design", type=Path, required=True, help="Saved Step 0 local_physics.json")
    parser.add_argument("--prior", type=Path, required=True, help="Directory containing saved Step 0 references")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--franka-sigma003", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "shards").mkdir(exist_ok=True)
    assets = verify_assets(args.design, args.prior)
    refs_path = args.prior / "references.npz"
    with np.load(refs_path) as f:
        references = {task: (f[task + "_references"], f[task + "_targets"]) for task in ("eight", "star")}
    assert all(ref.shape == (FRANKA_STEPS + 1, 14) and target.shape == (FRANKA_STEPS + 1, 3)
               for ref, target in references.values())
    jobs = experiment_grid(args.franka_sigma003)
    count = sum(len(job.seeds) for job in jobs)
    config = dict(
        design=str(args.design), design_sha256=digest(args.design), reference_archive=str(refs_path),
        reference_sha256=digest(refs_path), horizon=HORIZON, kappa_safe=0., franka_sigma003=args.franka_sigma003,
        noise_seed=NOISE_SEED, pendulum_seeds=PENDULUM_SEEDS, franka_seeds=FRANKA_SEEDS,
        training_sigma=TRAIN_SIGMA, numpy=np.__version__, scipy=scipy.__version__, torch=torch.__version__,
        python=platform.python_version(), expected_episodes=count,
        physical_weights=dict(pendulum=dict(Q=[5.,.01], R=.1), franka=dict(Q=[10.]*10+[0.]*4, R=.1)),
        models=[{k: row[k] for k in ("system", "mode", "checkpoint_seed", "weights", "Q_n", "R_n",
                                      "trace_P", "dare_residual", "rho_model_closed")} for row in assets.values()],
    )
    config_path = args.output / "config.json"
    if config_path.exists():
        assert json.loads(config_path.read_text()) == json.loads(json.dumps(config)), "Output configuration changed"
    else:
        write_json(config_path, config)
    pending = [job for job in jobs if not all((args.output / "shards" / (job.stem + suffix)).is_file()
                                               for suffix in (".json", ".npz"))]
    reused = count - sum(len(job.seeds) for job in pending)
    print(f"{count} episodes, {reused} saved, {len(pending)} pending shards, {args.workers} workers", flush=True)
    started = perf_counter()
    reported = reused
    if pending:
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=mp.get_context("fork"),
                                 initializer=init_worker, initargs=(assets, references, args.output)) as pool:
            for done, future in enumerate(as_completed([pool.submit(run_job, job) for job in pending]), 1):
                stem, episodes, completed, wall = future.result()
                reported += episodes
                if done % 10 == 0 or done == len(pending) or completed != episodes:
                    print(f"{reported}/{count} episodes at {perf_counter()-started:.1f} s. "
                          f"{stem} {completed}/{episodes}, shard {wall:.2f} s", flush=True)
    simulation_s = perf_counter() - started
    benchmark_started = perf_counter()
    init_worker(assets, references, args.output)
    try:
        write_json(args.output / "microbenchmark.json", microbenchmark())
    finally:
        if PANDA is not None:
            PANDA.close()
    timings = dict(total_episodes=count, saved_episodes_at_start=reused,
                   workers=args.workers, simulation_s=simulation_s,
                   microbenchmark_s=perf_counter() - benchmark_started)
    write_json(args.output / "execution.json", timings)
    print(timings, flush=True)


if __name__ == "__main__":
    main()

