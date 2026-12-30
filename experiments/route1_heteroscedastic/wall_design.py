"""Define quiet and noisy walls using only paired simulator reference data."""

import argparse
import json
from pathlib import Path

import numpy as np
from stage1 import write_json

from experiments.rep_verification.data import coordinate_maps, save
from experiments.route1_heteroscedastic.calibration import MC_HORIZON, MC_REPEATS, simulate_mc
from experiments.route1_heteroscedastic.control import make_scenarios


SIDES = ("quiet", "noisy")
DEPTH_BAND = .02
FACE_ANCHORS = 64


def masks(scenario, face, band=DEPTH_BAND):
    center, scale, _ = coordinate_maps(scenario.system)
    normal = scenario.physical_Gamma[face]
    depth = ((scenario.refs[1:] * scale + center) @ normal - scenario.physical_gamma[face]) / np.linalg.norm(normal)
    return np.abs(depth) <= band


def variance_stats(samples, observer):
    error = samples - samples.mean(axis=1, keepdims=True)
    covariance = np.einsum("bri,brj->bij", error, error) / (samples.shape[1] - 1)
    true_std = np.sqrt(np.einsum("bi,bij,bj->b", observer, covariance, observer))
    diag_std = np.sqrt(np.einsum("bi,bi->b", observer**2, np.diagonal(covariance, axis1=1, axis2=2)))
    return true_std, diag_std


def reference_anchors(scenario):
    center, scale, limit = coordinate_maps(scenario.system)
    position = scenario.refs[:, :len(limit)] * scale[:len(limit)] + center[:len(limit)]
    commands = np.clip(np.diff(position, axis=0) / (.02 * limit), -1., 1.)
    xs, us, normals, ids, faces = [], [], [], [], []
    for i in range(len(scenario.Gamma)):
        local = np.flatnonzero(masks(scenario, i)[:scenario.steps - MC_HORIZON + 1])
        if not len(local):
            raise ValueError(f"{scenario.name} face {i} has no reference anchors")
        positions = np.linspace(0, len(local) - 1, min(FACE_ANCHORS, len(local)), dtype=int)
        indices = local[positions]
        xs.append(scenario.refs[indices])
        us.append(commands[indices[:, None] + np.arange(MC_HORIZON)])
        normal = scenario.physical_Gamma[i]
        converted = normal * scale
        normals.append(np.broadcast_to(converted, (len(indices), len(converted))))
        faces.extend([i] * len(indices))
        ids.extend(indices)
    return dict(x=np.concatenate(xs), u=np.concatenate(us), normals=np.concatenate(normals),
                step=np.asarray(ids), face=np.asarray(faces))


def prepare(root: Path, output: Path, references: Path, prior_walls: Path, workers: int) -> None:
    scenarios = make_scenarios(references, prior_walls)
    path = output / "wall_design.json"
    if path.is_file():
        for name, scenario in scenarios.items():
            if scenario.system == "franka":
                assert (output / "wall_mc" / (name + ".npz")).is_file()
        return
    design = {}
    with np.load(root / "data" / "pendulum_mc_route1.npz") as stored:
        # Calibration writes sorted group codes for heldout, noisy-wall, quiet-wall.
        assert np.array_equal(np.unique(stored["group_id"], return_counts=True)[1], [500, 128, 128])
        true, diagonal = variance_stats(stored["nominal"][:, :, 1], np.pi * stored["normals"])
        summaries = {}
        for side, code in (("quiet", 2), ("noisy", 1)):
            choice = stored["group_id"] == code
            summaries[side] = dict(std=float(true[choice].mean()), anchor_count=int(choice.sum()))
        design["1A"] = dict(quiet=1, noisy=0, summaries=summaries,
                             steps={side: int(masks(scenarios["1A"], face).sum()) for side, face in (("quiet", 1), ("noisy", 0))})

    for name, scenario in scenarios.items():
        if scenario.system != "franka":
            continue
        anchors = reference_anchors(scenario)
        file = output / "wall_mc" / f"{name}.npz"
        if file.is_file():
            with np.load(file) as stored:
                for key, value in anchors.items():
                    np.testing.assert_array_equal(stored[key], value)
                nominal = stored["nominal"]
        else:
            nominal, ood = simulate_mc("franka", anchors, MC_REPEATS, workers)
            save(file, **anchors, nominal=nominal, ood=ood)
        true, diagonal = variance_stats(nominal[:, :, 1], anchors["normals"])
        summaries = []
        for face in range(len(scenario.Gamma)):
            selected = anchors["face"] == face
            summaries.append(dict(
                face=face, reference_steps=int(masks(scenario, face).sum()), anchors=int(selected.sum()),
                std=float(true[selected].mean()), diagonal_std=float(diagonal[selected].mean()),
                signed_diag_error_pct=float(100 * np.mean(diagonal[selected] / true[selected] - 1.)),
                abs_diag_error_pct=float(100 * np.mean(np.abs(diagonal[selected] / true[selected] - 1.))),
            ))
        ranking = sorted(summaries, key=lambda row: row["std"])
        design[name] = dict(quiet=ranking[0]["face"], noisy=ranking[-1]["face"], faces=summaries,
                            noisy_to_quiet_std_ratio=ranking[-1]["std"] / ranking[0]["std"])
        print(name, design[name], flush=True)
    write_json(path, design)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--references", type=Path, required=True)
    parser.add_argument("--prior-walls", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    prepare(args.root, args.output, args.references, args.prior_walls, args.workers)


if __name__ == "__main__":
    main()
