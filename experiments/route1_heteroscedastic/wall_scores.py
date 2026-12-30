"""Measure Stage II and quiet/noisy calibration on the exact wall contexts."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import chi2
import torch

from run_closed_loop import CautiousLQTController, FRANKA_SEEDS, PENDULUM_SEEDS, PENDULUM_STEPS
from run_manifold import PhysicalCase
from stage1 import MODES, write_json
from stage2 import head_path

from experiments.rep_verification.data import coordinate_maps
from experiments.route1_heteroscedastic import rank3
from experiments.route1_heteroscedastic.calibration import gaussian_scores, rollout, write_csv
from experiments.route1_heteroscedastic.control import archived_heads, archived_model, assemble_case, model_record
from experiments.route1_heteroscedastic.make_data import BACKGROUNDS
from experiments.route1_heteroscedastic.panda_noise import DisturbedPanda
from experiments.route1_heteroscedastic.train import HEADS
from experiments.route1_heteroscedastic.wall_design import SIDES, variance_stats


def stage_ii(root, output):
    rows = []
    for system in ("pendulum", "franka"):
        methods = HEADS + (rank3.RANK3,) if system == "franka" else HEADS
        for mode in MODES:
            for item in model_record(root, system, mode)["rows"]:
                for method in methods:
                    seed = item["seed"]
                    if method == rank3.RANK3:
                        folder = rank3.head_dir(output, mode, seed)
                    else:
                        folder = head_path(root, system, mode, method, seed)
                    result = json.loads((folder / "metrics.json").read_text())
                    assert result["stage1_max_change"] == 0.
                    rows.append(dict(system=system, mode=mode, seed=seed, method=method,
                                     parameters=result["parameters"], **result["val"]))
    write_csv(output / "tables" / "stage2_by_seed.csv", rows)


def wall_data(root, output, zones):
    data = []
    with np.load(root / "data" / "pendulum_mc_route1.npz") as stored:
        for side, code in (("quiet", 2), ("noisy", 1)):
            context = stored["group_id"] == code
            data.append(("pendulum", "1A", side, stored["origin"][context], stored["x"][context],
                         stored["u"][context], np.pi * stored["normals"][context],
                         [stored[name][context] for name in ("nominal", "ood")]))
    for name in ("eight-2A", "eight-2B", "star-2A", "star-2B"):
        with np.load(output / "wall_mc" / f"{name}.npz") as stored:
            for side in SIDES:
                subset = stored["face"] == zones[name][side]
                data.append(("franka", name, side, stored["step"][subset], stored["x"][subset],
                             stored["u"][subset], stored["normals"][subset],
                             [stored[key][subset] for key in ("nominal", "ood")]))
    return data


@torch.no_grad()
def fit_scores(root, output):
    zones = json.loads((output / "wall_design.json").read_text())
    models = {}
    rows = []
    for system, name, side, indices, xx, uu, observer, draws in wall_data(root, output, zones):
        x, u = torch.from_numpy(xx), torch.from_numpy(uu)
        if system not in models:
            records = []
            for mode in MODES:
                for item in model_record(root, system, mode)["rows"]:
                    model = archived_model(item, system, mode)
                    heads = archived_heads(root, item, system, mode, model)
                    if system == "franka":
                        heads[rank3.RANK3] = rank3.load(output, model, mode, item["seed"])
                    records.append((mode, item["seed"], model, heads))
            models[system] = records
        for mode, seed, model, heads in models[system]:
            for sigma, observed in zip(BACKGROUNDS, draws):
                obs1 = torch.from_numpy(observed[:, :, 0].copy())
                obs_mean = obs1.mean(dim=1, keepdim=True)
                true_std, diag_std = variance_stats(observed[:, :, 1], observer)
                tests = [(method, method, 0.) for method in heads]
                if sigma > BACKGROUNDS[0]:
                    lrd = rank3.RANK3 if system == "franka" else "JacBlock-LRD"
                    tests.extend((method+"+Shift", method, sigma**2-BACKGROUNDS[0]**2) for method in ("Const-Cov", lrd))
                for label, method, increment in tests:
                    means, covariances = rollout(model, heads[method], x, u, increment)
                    n = model.n
                    mu = means[0][:, :n]
                    low = torch.linalg.cholesky(covariances[0][:, :n, :n])
                    nll, m2 = gaussian_scores(obs1 - mu[:, None], low)
                    _, centered = gaussian_scores(obs1 - obs_mean, low)
                    limit = chi2.ppf(.9, n)
                    projected = covariances[1][:, :n, :n].numpy()
                    predicted_std = np.sqrt(np.einsum("bi,bij,bj->b", observer, projected, observer))
                    scores = dict(
                        nll=nll.mean(1).numpy(), nmse=m2.mean(1).numpy()/n,
                        cov90=100 * (m2 <= limit).double().mean(1).numpy(),
                        centered_nmse=centered.mean(1).numpy()/n,
                        centered_cov90=100 * (centered <= limit).double().mean(1).numpy(),
                        predicted_std=predicted_std, true_std=true_std, diagonalized_true_std=diag_std,
                        std_error_pct=100*np.abs(predicted_std/true_std-1.),
                    )
                    assert all(np.isfinite(value).all() for value in scores.values())
                    for j, index in enumerate(indices):
                        rows.append(dict(system=system, scenario=name, mode=mode, seed=seed, side=side,
                                         sigma=sigma, method=label, context=int(index),
                                         **{key: value[j] for key, value in scores.items()}))
    write_csv(output / "tables" / "wall_calibration_by_context.csv", rows)
    print(f"Calibration contexts x seeds/methods {len(rows)}", flush=True)


class ZeroNoiseCase(PhysicalCase):
    """Reuse the previous zero-noise gate metrics and dynamics with new weights."""

    def __init__(self, case, design, panda):
        self.system, self.mode = case.system, case.mode
        self.panda = panda if self.system == "franka" else None
        self.reference = np.asarray(design["reference"], dtype=float)
        self.n, self.m = case.model.n, case.model.m
        self.zero_u, self.zero_x = np.zeros(self.m), np.zeros(self.n)
        center, self.scale, self.limit = coordinate_maps(self.system)
        self.r_phys = .1 * np.eye(self.m)
        terminal = np.asarray(design["P_f"])
        warm = np.zeros((self.m, case.model.h))
        warm[:, :self.n] = case.k
        if self.panda is None:
            low, high = -np.ones(self.n), np.ones(self.n)
        else:
            env = self.panda.env
            low = (np.r_[env.joint_low, env.joint_vel_low]-center) / self.scale
            high = (np.r_[env.joint_high, env.joint_vel_high]-center) / self.scale
        self.ctl = CautiousLQTController(
            case.model, case.heads["JacBlock-Diag"], case.q, case.r, terminal, low, high,
            horizon=5, initial_gain=warm, kappa_safe=0., enable_cautious_cov=False,
            enable_linear_cautious=False, project_reference=False, jacobian_rollout_mode="closed_loop",
        )


@torch.no_grad()
def zero_gate(root, output, references):
    with np.load(references) as source:
        ref, target = source["eight_references"], source["eight_targets"]
    panda = DisturbedPanda()
    results, traces = [], {}
    try:
        for design in json.loads((root / "manifold_dare.json").read_text()):
            case = assemble_case(root, design)
            gate = ZeroNoiseCase(case, design, panda)
            local = gate.local_closed(gate.ctl, 5)
            if case.system == "franka":
                seeds, refs, targets = FRANKA_SEEDS[:1], ref, target
            else:
                seeds, refs, targets = PENDULUM_SEEDS[:10], np.zeros((PENDULUM_STEPS+1, 2)), None
            for seed in seeds:
                row, trace = gate.simulate(gate.ctl, 5, refs, targets, seed)
                row.update(system=case.system, mode=case.mode, model_seed=case.seed,
                           selected=design["selected"], val_mse10=design["val"]["mse_10"],
                           rho_sim=local["rho_sim"], rho_sim_det_mpc=design["rho_sim_det_mpc"])
                results.append(row)
                key = f"{case.system}_{case.mode}_{case.seed}_{seed}"
                traces.update({f"{key}_{name}": value for name, value in trace.items()})
            passing = sum(row["passed"] for row in results[-len(seeds):])
            print(case.system, case.mode, case.seed, local["rho_sim"], f"gate {passing}/{len(seeds)}", flush=True)
    finally:
        panda.close()
    write_json(output / "zero_gate.json", results)
    np.savez_compressed(output / "zero_gate_traces.npz", **traces)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--references", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    stage_ii(args.root, args.output)
    zero_gate(args.root, args.output, args.references)
    fit_scores(args.root, args.output)


if __name__ == "__main__":
    main()
