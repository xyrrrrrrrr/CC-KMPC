"""Paired conditional-noise and multi-step audits for archived Det-L2 models."""

import argparse
from itertools import product
from pathlib import Path
import json

import numpy as np
import torch

from data import HORIZON, NOISES, SYSTEMS, TRAIN_NOISE, archive
from extend_ood import mc_path, suffix_path
from metrics import predictive_scores
from moment_audit import causal_audit, propagate
from stage1 import MODES, SEEDS, load_model, write_json
from stage2 import head_path, load_head
from train_covariance import HEADS, representation_path


DIAG = "JacBlock-Diag"
COVERAGE_BOUNDS = (.85, .95)
TRACE_BOUNDS = (.5, 2.)
MEAN_BIAS_LIMIT = 1.
OOD_HORIZONS = (1, 5, 10)


def validation_selection(source, output, system, mode):
    table = []
    for seed in SEEDS:
        origin = representation_path(source, system, mode, seed)
        representation = json.loads((origin / "metrics.json").read_text())["val"]
        covariance = json.loads((head_path(output, system, mode, DIAG, seed) / "metrics.json").read_text())["val"]
        table.append(dict(seed=seed, mse_1=representation["mse_1"], mse_10=representation["mse_10"],
                          phys_nll=covariance["phys_nll"], full_nll=covariance["nll"]))
    mean = min(table, key=lambda row: (row["mse_10"], row["mse_1"], row["seed"]))
    pair = min(table, key=lambda row: (row["phys_nll"], row["mse_10"], row["seed"]))
    return dict(table=table, seed_D=mean["seed"], seed_C_E=pair["seed"])


def read_mc(source, output, system, sigma):
    with np.load(mc_path(source, system, sigma)) as cached:
        x, u, samples, ids = [cached[key] for key in ("x", "u", "samples", "indices")]
    assert len(np.unique(ids)) == len(x) == 200
    if sigma == TRAIN_NOISE:
        assert samples.shape == (200, 500, HORIZON, x.shape[-1])
    else:
        assert samples.shape == (200, 200, 5, x.shape[-1])
        with np.load(suffix_path(output, system, sigma)) as extended:
            np.testing.assert_array_equal(extended["indices"], ids)
            np.testing.assert_array_equal(extended["x"], x)
            np.testing.assert_array_equal(extended["u"][:, :5], u)
            assert extended["samples"].shape == samples.shape
            u = extended["u"]
            samples = np.concatenate((samples, extended["samples"]), axis=2)
    with np.load(archive(source, system, "test")) as file:
        np.testing.assert_array_equal(x, file["x"][ids, 0])
        np.testing.assert_array_equal(u, file["u"][ids, :u.shape[1]])
    return tuple(torch.from_numpy(a).double() for a in (x, u, samples))


def evaluate_moments(model, head, name, mc, horizons, sigma, shift=False):
    x, u, samples = mc
    covariance_shift = None
    if shift:
        assert name == DIAG and sigma > TRAIN_NOISE
        # The unshifted diagonal head already has a strictly positive floor.
        # A positive scalar shift preserves that floor in every eigenvalue.
        covariance_shift = (sigma**2 - TRAIN_NOISE**2) * torch.eye(model.n, dtype=x.dtype)
    mean, cov = propagate(model, head, name, x, u[:, :max(horizons)], shift=covariance_shift)
    rows = []
    for i in horizons:
        index = i - 1
        row = predictive_scores(samples[:, :, index], mean[:, index], cov[:, index])
        row.update(horizon=i, head=name, sigma=sigma, shifted=shift,
                   anchors=len(samples), repeats=samples.shape[1])
        row["trace_ratio"] = row["trace"] / row["mc_trace"] if row["mc_trace"] > 0. else None
        row["mean_bias_ratio"] = model.n * row["mean_mse"] / row["mc_trace"] if row["mc_trace"] > 0. else None
        row["sample_mse"] = row["mean_mse"] + row["mc_trace"] * (1. - 1. / row["repeats"]) / model.n
        rows.append(row)
    return rows


def assess_horizon(rows):
    """Largest contiguous prefix satisfying all three empirical criteria."""
    assert [row["horizon"] for row in rows] == list(range(1, HORIZON + 1))
    horizons = []
    for row in rows:
        tests = dict(coverage=COVERAGE_BOUNDS[0] <= row["ell_90"] <= COVERAGE_BOUNDS[1],
                     trace=TRACE_BOUNDS[0] <= row["trace_ratio"] <= TRACE_BOUNDS[1],
                     mean_bias=row["mean_bias_ratio"] <= MEAN_BIAS_LIMIT)
        horizons.append(dict(horizon=row["horizon"], **tests, all=all(tests.values())))
    failure = next((row for row in horizons if not row["all"]), None)
    return dict(h_star=HORIZON if failure is None else failure["horizon"] - 1,
                first_failure=failure, horizons=horizons)


def read_model(source, system, mode, seed):
    path = representation_path(source, system, mode, seed)
    return load_model(path, system, mode, torch.device("cpu")).double()


def audit_case(source, output, system, mode):
    selection = validation_selection(source, output, system, mode)
    seed_D, seed_C_E = selection["seed_D"], selection["seed_C_E"]
    xh = source / "data" / f"{system}_mc_C.npz"
    with np.load(xh) as file:
        assert file["samples"].shape[:2] == (500, 200)
    pair_model = read_model(source, system, mode, seed_C_E)
    pair_head = load_head(output, system, mode, DIAG, seed_C_E, pair_model)
    causal = causal_audit(source, system, pair_model, {DIAG: pair_head})
    previous = json.loads((source / "evaluation" / f"{system}_{mode}.moments.json").read_text())
    before = previous["causal"]
    assert causal["indices"] == before["indices"]

    model = read_model(source, system, mode, seed_D)
    nominal_mc = read_mc(source, output, system, TRAIN_NOISE)
    horizons = tuple(range(1, HORIZON + 1))
    nominal, reliability = [], {}
    for name in HEADS:
        head = load_head(output, system, mode, name, seed_D, model)
        rows = evaluate_moments(model, head, name, nominal_mc, horizons, TRAIN_NOISE)
        reliability[name] = assess_horizon(rows)
        for row, criteria in zip(rows, reliability[name]["horizons"]):
            row.update(criterion_coverage=criteria["coverage"], criterion_trace=criteria["trace"],
                       criterion_mean=criteria["mean_bias"], criterion_all=criteria["all"])
        nominal.extend(rows)
    ood = []
    for sigma in NOISES:
        mc = nominal_mc if sigma == TRAIN_NOISE else read_mc(source, output, system, sigma)
        for shifted in (False, True) if sigma > TRAIN_NOISE else (False,):
            rows = evaluate_moments(pair_model, pair_head, DIAG, mc, OOD_HORIZONS, sigma, shift=shifted)
            ood.extend(rows)

    old_tail = next(r for r in previous["nominal"] if r["head"] == DIAG and r["horizon"] == HORIZON)
    previous_baseline = dict(seed=previous["seed"], physical_noise_share=before["noise_share_phys"],
                             full_noise_share=before["noise_share_full"],
                             horizon15_trace_ratio=old_tail["trace"] / old_tail["mc_trace"])
    return dict(system=system, mode=mode, selection=selection, causal=causal,
                nominal=nominal, ood=ood, reliability=reliability, previous_baseline=previous_baseline)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--system", choices=(*SYSTEMS, "both"), default="both")
    args = parser.parse_args()
    torch.set_num_threads(1)
    systems = SYSTEMS if args.system == "both" else (args.system,)
    for system, mode in product(systems, MODES):
        result = audit_case(args.source, args.output, system, mode)
        write_json(args.output / "evaluation" / f"{system}_{mode}.json", result)
        print(f"{system}/{mode}: seed C/E={result['selection']['seed_C_E']}, "
              f"D={result['selection']['seed_D']}, H*={result['reliability'][DIAG]['h_star']}", flush=True)


if __name__ == "__main__":
    main()
