"""Simulate the original trajectory design with Route 1 process innovations."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from experiments.rep_verification.data import HORIZON, SIZES, SPLIT_SEEDS, SYSTEMS, archive, coordinate_maps, save
from experiments.route1_heteroscedastic import pendulum
from experiments.route1_heteroscedastic.panda_noise import DisturbedPanda


BACKGROUNDS = (pendulum.TRAIN_BACKGROUND_STD, pendulum.OOD_BACKGROUND_STD)
DRAW_DIM = {"pendulum": 3, "franka": 24}
CHANNEL_SEED = 2026120321


def panda_rollouts(initial: np.ndarray, commands: np.ndarray, draws: np.ndarray, sigma: float) -> np.ndarray:
    """Roll trajectories after resetting each one to its paired initial state."""
    panda = DisturbedPanda()
    try:
        states = np.empty((len(initial), commands.shape[1] + 1, 14))
        states[:, 0] = initial
        for i, x0 in enumerate(initial):
            panda.restart(x0)
            for k, u in enumerate(commands[i]):
                states[i, k + 1] = panda.disturbed_step(u, draws[i, k], sigma)
        return states
    finally:
        panda.close()


def pendulum_rollouts(initial: np.ndarray, commands: np.ndarray, draws: np.ndarray, sigma: float) -> np.ndarray:
    states = np.empty((len(initial), commands.shape[1] + 1, 2))
    states[:, 0] = initial
    for k in range(commands.shape[1]):
        states[:, k + 1] = pendulum.step(states[:, k], commands[:, k], draws[:, k, 0], draws[:, k, 1:], sigma)
    return states


def generate(root: Path, system: str, workers: int, smoke: bool) -> None:
    _, scale, limit = coordinate_maps(system)
    halfwidth = np.array([3., 2.]) if system == "pendulum" else np.r_[np.full(7, .35), np.full(7, .15)]
    counts = (40, 16, 12) if smoke else SIZES[system]
    timings = {}
    for (split, seed), count in zip(SPLIT_SEEDS.items(), counts):
        rng = np.random.default_rng(seed)
        x0 = rng.uniform(-halfwidth, halfwidth, size=(count, len(scale))) / scale
        u = rng.uniform(-1., 1., size=(count, HORIZON, len(limit)))
        background = rng.standard_normal((count, HORIZON, len(scale)))
        channel_rng = np.random.default_rng(np.random.SeedSequence([CHANNEL_SEED, seed]))
        channel = channel_rng.standard_normal((count, HORIZON, DRAW_DIM[system] - len(scale)))
        draws = np.concatenate((channel, background), axis=-1)
        for sigma in BACKGROUNDS if split == "test" else BACKGROUNDS[:1]:
            path = archive(root, system, split, sigma)
            if path.is_file():
                with np.load(path) as ready:
                    assert ready["x"].shape == (count, HORIZON + 1, len(scale)), path
                    np.testing.assert_array_equal(ready["u"], u.astype(np.float32))
                continue
            began = perf_counter()
            if system == "pendulum":
                states = pendulum_rollouts(x0, u, draws, sigma)
            else:
                chunks = min(2 * workers, count)
                split_arrays = [np.array_split(a, chunks) for a in (x0, u, draws)]
                with ProcessPoolExecutor(max_workers=workers) as pool:
                    sections = pool.map(panda_rollouts, *split_arrays, [sigma] * chunks)
                    states = np.concatenate(list(sections), axis=0)
            save(path, x=states.astype(np.float32), u=u.astype(np.float32))
            timings[path.stem] = perf_counter() - began
            print(f"{path.stem} {states.shape} {timings[path.stem]:.2f}s", flush=True)
    timing_path = root / "data" / f"{system}_dataset_times.json"
    previous = json.loads(timing_path.read_text()) if timing_path.exists() else {}
    timing_path.write_text(json.dumps(previous | timings, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--system", choices=(*SYSTEMS, "both"), default="both")
    parser.add_argument("--workers", type=int, default=20)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    for system in SYSTEMS if args.system == "both" else (args.system,):
        generate(args.output, system, args.workers, args.smoke)


if __name__ == "__main__":
    main()
