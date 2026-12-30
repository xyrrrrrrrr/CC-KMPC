"""Extend the cached OOD Monte Carlo sequences from five to ten steps."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from data import HORIZON, NOISES, SYSTEMS, TRAIN_NOISE, archive, save, simulate_mc_part


def mc_path(root, system, sigma):
    return root / "data" / f"{system}_mc_horizon_{sigma:g}.npz"


def suffix_path(root, system, sigma):
    return root / "data" / f"{system}_mc_steps_6_to_10_{sigma:g}.npz"


def extend(source, output, system, sigma, workers):
    with np.load(mc_path(source, system, sigma)) as cached:
        x, u, samples, anchors = [cached[key] for key in ("x", "u", "samples", "indices")]
    with (np.load(mc_path(source, system, TRAIN_NOISE)) as nominal,
          np.load(archive(source, system, "test")) as test):
        full_u = test["u"][anchors, :10].astype(np.float64)
        np.testing.assert_array_equal(anchors, nominal["indices"])
        np.testing.assert_array_equal(x, nominal["x"])
        np.testing.assert_array_equal(u, full_u[:, :5])
        np.testing.assert_array_equal(full_u, nominal["u"][:, :10])
        assert nominal["samples"].shape[1:3] == (500, HORIZON)
    assert samples.shape == (200, 200, 5, x.shape[-1])
    part_count = min(len(x), workers * 3)
    jobs = [(system, i, positions, inputs, sigma, samples.shape[1], 10, 500)
            for i, positions, inputs in zip(*(np.array_split(a, part_count) for a in (anchors, x, full_u)))]
    # Replay the prefix to restore the inputs and internal simulator state that
    # produce step six. Preserve the original prefix after verifying equality.
    if system == "franka":
        with ProcessPoolExecutor(max_workers=workers) as pool:
            continuation = np.concatenate(list(pool.map(simulate_mc_part, jobs)))
    else:
        continuation = np.concatenate([simulate_mc_part(job) for job in jobs])
    np.testing.assert_array_equal(continuation[:, :, :5], samples)
    save(suffix_path(output, system, sigma), samples=continuation[:, :, 5:],
         indices=anchors, x=x, u=full_u)
    print(f"{system} sigma={sigma:g}: cached steps 1-5 match bitwise, saved steps 6-10", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--system", choices=(*SYSTEMS, "both"), default="both")
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()
    systems = SYSTEMS if args.system == "both" else (args.system,)
    for system in systems:
        for sigma in NOISES:
            if sigma != TRAIN_NOISE:
                extend(args.source, args.output, system, sigma, args.workers)


if __name__ == "__main__":
    main()
