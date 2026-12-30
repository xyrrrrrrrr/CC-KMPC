"""Prepare paired trajectory data and simulator Monte Carlo for the representation suite."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
from time import perf_counter

import numpy as np

SYSTEMS = ("pendulum", "franka")
NOISES = (0.0, 0.001, 0.002, 0.003, 0.005)
TRAIN_NOISE = 0.002
HORIZON = 15
SIZES = {"pendulum": (15000, 3000, 2000), "franka": (25000, 5000, 2000)}
SPLIT_SEEDS = {"train": 2026120301, "val": 2026120302, "test": 2026120303}


def archive(root, system, split, sigma=TRAIN_NOISE):
    return root / "data" / f"{system}_{split}_{sigma:g}.npz"


def coordinate_maps(system):
    if system == "pendulum":
        return np.zeros(2), np.array([np.pi, 8.]), np.array([8.])
    center = np.r_[0., -.78, 0., -2.35, 0., 1.57, .78, np.zeros(7)]
    return center, np.r_[.60, .70, .70, .90, .40, .70, .40, np.ones(7)], np.full(7, .3)


def pendulum_step(x, u):
    """Repository semi-implicit Euler, applied to normalized arrays."""
    theta = x[..., 0] * np.pi
    velocity = x[..., 1] * 8.
    velocity = velocity + .02 * (15. * np.sin(theta) + 24. * u[..., 0])
    return np.stack(((theta + .02 * velocity) / np.pi, velocity / 8.), axis=-1)


class Panda:
    """Run the repository environment with joint-only I/O through PyBullet."""

    def __init__(self):
        import pybullet
        from rkvae import System

        self.system = System("franka")
        self.env = self.system.env
        self.pb = pybullet
        self.joints = tuple(range(7))
        self.center, self.scale, self.limit = coordinate_maps("franka")
        np.testing.assert_array_equal(self.center, self.system.center)
        np.testing.assert_array_equal(self.scale, self.system.scale)
        np.testing.assert_array_equal(self.limit, self.system.limit)
        self.reset_snapshot = self.pb.saveState(physicsClientId=self.env.client)

    def close(self):
        self.pb.removeState(self.reset_snapshot, physicsClientId=self.env.client)
        self.system.close()

    def restart(self, x):
        self.pb.restoreState(self.reset_snapshot, physicsClientId=self.env.client)
        self.set(x)

    def set(self, x):
        raw = x * self.scale + self.center
        for j in self.joints:
            self.pb.resetJointState(self.env.robot, j, raw[j], raw[j+7], physicsClientId=self.env.client)

    def step(self, u):
        self.pb.setJointMotorControlArray(
            self.env.robot, self.joints, self.pb.VELOCITY_CONTROL,
            targetVelocities=np.clip(u, -1., 1.) * self.limit, physicsClientId=self.env.client,
        )
        for _ in range(self.env.frame_skip):
            self.pb.stepSimulation(physicsClientId=self.env.client)
        data = self.pb.getJointStates(self.env.robot, self.joints, physicsClientId=self.env.client)
        x = np.array([d[:2] for d in data]).T.reshape(14)
        return (x - self.center) / self.scale

    def verify(self):
        rng = np.random.default_rng(2026120300)
        x = rng.uniform(-.2, .2, 14)
        commands = rng.uniform(-1., 1., (12, 7))
        noises = .002 * rng.standard_normal((12, 14))
        self.system.set(x * self.scale + self.center)
        reference = []
        for u, noise in zip(commands, noises):
            self.env.step(u * self.limit)
            noisy = self.system.state() + noise * self.scale
            reference.append(self.system.norm(self.system.set(noisy)))
        self.restart(x)
        observed = []
        for u, noise in zip(commands, noises):
            x = self.step(u) + noise
            self.set(x)
            observed.append(x)
        np.testing.assert_allclose(reference, observed, rtol=1e-10, atol=1e-11)
        return float(np.max(np.abs(np.asarray(reference) - observed)))


def panda_trajectories(initial, controls, noise):
    """All rows are independent open-loop experiments with post-step noise."""
    simulator = Panda()
    try:
        samples = np.empty((len(initial), controls.shape[-2] + 1, 14))
        for j, x0 in enumerate(initial):
            samples[j, 0] = x0
            simulator.restart(x0)
            for k, u in enumerate(controls[j]):
                x = simulator.step(u) + noise[j, k]
                samples[j, k+1] = x
                # System.step overwrites state with the noisy joint coordinates.
                simulator.set(x)
    finally:
        simulator.close()
    return samples


def pendulum_trajectories(initial, controls, noise):
    samples = np.empty((len(initial), controls.shape[-2] + 1, 2))
    samples[:, 0] = initial
    for k in range(controls.shape[1]):
        samples[:, k+1] = pendulum_step(samples[:, k], controls[:, k]) + noise[:, k]
    return samples


def simulate(system, initial, controls, noise, workers):
    if system == "pendulum":
        return pendulum_trajectories(initial, controls, noise)
    chunks = min(2 * workers, len(initial))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        result = list(pool.map(panda_trajectories, *[np.array_split(a, chunks) for a in (initial, controls, noise)]))
    return np.concatenate(result, axis=0)


def save(path, **arrays):
    if not all(np.isfinite(value).all() for value in arrays.values()):
        raise FloatingPointError(f"Nonfinite simulator outputs for {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, **arrays)
    tmp.replace(path)


def datasets(root, system, workers, small=False):
    times_path = root / "data" / f"{system}_dataset_times.json"
    timings = json.loads(times_path.read_text()) if times_path.exists() else {}
    count_by_split = (40, 16, 12) if small else SIZES[system]
    center, scale, limit = coordinate_maps(system)
    halfwidth = np.array([3., 2.]) if system == "pendulum" else np.r_[np.full(7, .35), np.full(7, .15)]
    for (split, seed), count in zip(SPLIT_SEEDS.items(), count_by_split):
        rng = np.random.default_rng(seed)
        x0 = rng.uniform(-halfwidth, halfwidth, size=(count, len(center))) / scale
        u = rng.uniform(-1., 1., size=(count, HORIZON, len(limit)))
        innovation = rng.standard_normal((count, HORIZON, len(center)))
        for sigma in NOISES if split == "test" else (TRAIN_NOISE,):
            path = archive(root, system, split, sigma)
            if path.exists():
                with np.load(path) as data:
                    assert data["x"].shape == (count, HORIZON+1, len(center)), path
                continue
            start = perf_counter()
            x = simulate(system, x0, u, sigma * innovation, workers)
            save(path, x=x.astype(np.float32), u=u.astype(np.float32))
            timings[path.stem] = perf_counter() - start
            print(path.stem, x.shape, f"{timings[path.stem]:.2f} s", flush=True)
    with times_path.open("w") as file:
        json.dump(timings, file, indent=2)


def nominal_panda(xs, us):
    simulator = Panda()
    try:
        y_all = []
        for x, u in zip(xs, us):
            simulator.restart(x)
            y_all.append(simulator.step(u))
        return np.asarray(y_all)
    finally:
        simulator.close()


def one_step_mc(root, system, workers, small=False):
    """Add independent Gaussian innovations to the exact deterministic plant step."""
    path = root / "data" / f"{system}_mc_C.npz"
    if path.exists():
        return
    with np.load(archive(root, system, "test")) as val:
        x = val["x"][:, :-1].reshape(-1, val["x"].shape[-1]).astype(np.float64)
        u = val["u"].reshape(-1, val["u"].shape[-1]).astype(np.float64)
    # Choose uniformly from test visits inside the declared environment box.
    if system == "pendulum":
        eligible = np.flatnonzero(np.all(np.abs(x) <= 1., axis=1))
    else:
        lower = np.r_[[-2.9, -1.8, -2.9, -3., -2.9, -.08, -2.9], np.full(7, -2.175)]
        upper = np.r_[[2.9, 1.8, 2.9, .08, 2.9, 3., 2.9], np.full(7, 2.175)]
        center, scale, _ = coordinate_maps(system)
        physical = x * scale + center
        eligible = np.flatnonzero(np.all((physical >= lower) & (physical <= upper), axis=1))
    rng = np.random.default_rng(2026120304)
    ids = rng.choice(eligible, 6 if small else 500, replace=False)
    x, u = x[ids], u[ids]
    if system == "pendulum":
        mean = pendulum_step(x, u)
    else:
        chunks = min(len(ids), workers)
        with ProcessPoolExecutor(max_workers=workers) as pool:
            mean = np.concatenate(list(pool.map(nominal_panda, np.array_split(x, chunks), np.array_split(u, chunks))))
    samples = mean[:, None, :] + .002 * rng.standard_normal((len(ids), 8 if small else 200, x.shape[-1]))
    save(path, x=x, u=u, samples=samples, deterministic_next=mean, indices=ids, eligible=np.array(len(eligible)))
    print(path.stem, samples.shape, flush=True)


def simulate_mc_part(job):
    system, indices, x, u, sigma, repeats, horizon, full_repeats = job
    n, m = x.shape[-1], u.shape[-1]
    innovations = np.stack([
        np.random.default_rng(np.random.SeedSequence([2026120305, int(i)])).standard_normal((full_repeats, HORIZON, n))[:repeats, :horizon]
        for i in indices
    ])
    initial = np.repeat(x, repeats, axis=0)
    controls = np.repeat(u[:, :horizon], repeats, axis=0)
    noise = (sigma * innovations).reshape(-1, horizon, n)
    solver = panda_trajectories if system == "franka" else pendulum_trajectories
    return solver(initial, controls, noise)[:, 1:].reshape(-1, repeats, horizon, n).astype(np.float32)


def horizon_mc(root, system, workers, sigma, small=False):
    """All MC conditions share test anchors and, where available, random draws."""
    path = root / "data" / f"{system}_mc_horizon_{sigma:g}.npz"
    if path.exists():
        return
    count = 6 if small else 200
    full_repeats = 10 if small else 500
    horizon = HORIZON if sigma == TRAIN_NOISE else 5
    repeats = full_repeats if sigma == TRAIN_NOISE else (8 if small else 200)
    with np.load(archive(root, system, "test")) as val:
        indices = np.random.default_rng(2026120306).choice(len(val["x"]), count, replace=False)
        xs, us = val["x"][indices, 0].astype(np.float64), val["u"][indices, :horizon].astype(np.float64)
    chunks = min(count, 3 * workers)
    jobs = [(system, i, x, u, sigma, repeats, horizon, full_repeats)
            for i, x, u in zip(np.array_split(indices, chunks), np.array_split(xs, chunks), np.array_split(us, chunks))]
    if system == "franka":
        with ProcessPoolExecutor(max_workers=workers) as pool:
            samples = np.concatenate(list(pool.map(simulate_mc_part, jobs)))
    else:
        samples = np.concatenate([simulate_mc_part(job) for job in jobs])
    save(path, x=xs, u=us, samples=samples, indices=indices)
    print(path.stem, samples.shape, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--system", choices=SYSTEMS, required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--stage", choices=("data", "mc"), required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.stage == "data":
        if args.system == "franka":
            simulator = Panda()
            try:
                print("PyBullet adapter max delta", simulator.verify(), flush=True)
            finally:
                simulator.close()
        datasets(args.output, args.system, args.workers, args.smoke)
    else:
        one_step_mc(args.output, args.system, args.workers, args.smoke)
        for sigma in (TRAIN_NOISE, 0., .001, .003, .005):
            horizon_mc(args.output, args.system, args.workers, sigma, args.smoke)


if __name__ == "__main__":
    main()
