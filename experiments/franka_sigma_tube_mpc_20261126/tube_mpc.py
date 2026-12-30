"""State-dependent covariance Tube MPC feasibility study on the frozen Franka model.

The script keeps the physical process-noise injection unchanged.  It compares
two Tube MPC controllers that share the same nominal model, bias model, LQR
ancillary feedback, horizon, risk allocation, and input mapping:

* tube_fixed: one global diagonal covariance, matched to the mean of Sigma_phi;
* tube_state: Sigma_phi evaluated at each nominal future state.

The deterministic one-step model error is fitted separately to repeated-noise
conditional means. Its held-out componentwise maximum is propagated as a common
empirical robust tube.  The covariance contribution is a 95-percent chance
tube allocated by a Bonferroni bound over ten prediction steps, seven joint
position constraints, and seven input constraints.
"""
import argparse
import copy
import json
import os
import sys
import time
from pathlib import Path

for name in ["OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"]:
    os.environ.setdefault(name, "1")

import cvxpy as cp
import numpy as np
import torch
from scipy.linalg import solve_discrete_are
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/franka_sigma_feasibility_20261125"))
from feasibility import Study, write_json


BASE = ROOT / "results/franka_sigma_feasibility_20261125"
OUT = ROOT / "results/franka_sigma_tube_mpc_20261126"
HORIZON = 3000
TUBE_HORIZON = 10
DT = 0.02
SIGMA_DEFAULT = 0.005
CAL_SIGMA = 0.005
RISK = 0.05
SEEDS = {"calibration": 26112601, "pilot": 26112611, "test": 26112621}


def save_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def ridge_fit(x, y, ridge=1e-3):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    center = x.mean(axis=0)
    scale = np.maximum(x.std(axis=0), 1e-6)
    xs = (x - center) / scale
    intercept = y.mean(axis=0)
    reg = ridge * np.eye(xs.shape[1])
    coef = np.linalg.solve(xs.T @ xs + len(xs) * reg, xs.T @ (y - intercept))
    return {"center": center, "scale": scale, "coef": coef, "intercept": intercept}


def ridge_predict(model, x):
    return (np.asarray(x) - model["center"]) / model["scale"] @ model["coef"] + model["intercept"]


def compute_calibration_split(study, split):
    """Re-estimate next-state innovation covariance and conditional mean."""
    cache = OUT / f"calibration_{split}.npz"
    if cache.exists():
        a = np.load(cache)
        return {key: a[key].copy() for key in a.files}
    data = np.load(BASE / f"calibration_{split}.npz")
    states, inputs, z = data["states"], data["inputs"], data["z"]
    _, gx, current_features, _ = study.encode(states, extra=True)
    xi = inputs / study.input_scale * gx
    next_states = []
    for index, (x, u, zk) in enumerate(zip(states, inputs, z)):
        study.reset_simulation()
        study.system.reset(np.random.default_rng(index + 314159))
        study.system.set(x)
        study.system.step(u, 0.0, np.random.default_rng(index + 271828))
        next_states.append(study.system.state())
    next_states = np.asarray(next_states)
    _, _, next_features, _ = study.encode(next_states, extra=True)
    rng = np.random.default_rng(SEEDS["calibration"] + {"train": 0, "validation": 1, "test": 2}[split])
    mean_next, var_next, centered_samples = [], [], []
    for start in range(0, len(states), 8):
        stop = min(start + 8, len(states))
        # Antithetic draws preserve the physical Gaussian process-noise law
        # while reducing Monte Carlo error in the conditional mean estimate.
        eps = rng.standard_normal((stop-start, 64, study.n))
        v = CAL_SIGMA * study.system.scale * np.concatenate([eps, -eps], axis=1)
        draws = next_states[start:stop, None, :] + v
        lifted = study.encode(draws.reshape(-1, study.n))[0].reshape(stop-start, 128, study.h)
        mean = lifted.mean(axis=1)
        mean_next.append(mean)
        var_next.append(lifted.var(axis=1, ddof=1))
        centered_samples.append(lifted - mean[:, None, :])
    mean_next = np.concatenate(mean_next)
    var_next = np.concatenate(var_next)
    error = mean_next - (z @ study.A.T + xi @ study.B.T)
    result = {"states": states, "inputs": inputs, "z": z, "xi": xi,
              "current_features": current_features,
              "next_states": next_states, "next_features": next_features,
              "mean_next": mean_next, "variance_next": var_next,
              "innovation_samples": np.concatenate(centered_samples),
              "error_mean": error}
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, **result)
    return result


def prepare_models(study):
    """Fit epsilon_d separately and calibrate the common covariance mean."""
    OUT.mkdir(parents=True, exist_ok=True)
    model_file = OUT / "models.npz"
    report_file = OUT / "calibration_report.json"
    if model_file.exists() and report_file.exists() and json.loads(report_file.read_text()).get("calibration_version") == 2:
        a = np.load(model_file)
        model = {key: a[key].copy() for key in a.files}
        study.head.load_state_dict({"weight": torch.as_tensor(model["sigma_head_weight"]),
                                    "bias": torch.as_tensor(model["sigma_head_bias"])})
        study.head.eval()
        return model

    train = compute_calibration_split(study, "train")
    validation = compute_calibration_split(study, "validation")
    test = compute_calibration_split(study, "test")

    # Refit the variance head against repeated innovations around the nominal
    # next state, matching the location at which the MPC evaluates Sigma_phi.
    head = copy.deepcopy(study.head)
    target = train["variance_next"][:, study.n:] / CAL_SIGMA ** 2
    target_val = validation["variance_next"][:, study.n:] / CAL_SIGMA ** 2
    target_test = test["variance_next"][:, study.n:] / CAL_SIGMA ** 2
    xh = torch.as_tensor(train["next_features"], dtype=torch.float64)
    xhv = torch.as_tensor(validation["next_features"], dtype=torch.float64)
    yh = torch.as_tensor(target, dtype=torch.float64).clamp_min(1e-12)
    yhv = torch.as_tensor(target_val, dtype=torch.float64).clamp_min(1e-12)
    with torch.no_grad():
        head.weight.zero_()
        head.bias.copy_(torch.log(yh.mean(dim=0).clamp_min(1e-12)))
    # Fit log variance with validation-selected ridge regularization. This
    # retains the original affine log-variance head and controls extrapolation.
    candidates = []
    for strength in [1e-5, 1e-4, 1e-3, .01, .1, 1., 10.]:
        fit = ridge_fit(xh.numpy(), yh.log().numpy(), strength)
        score = float(np.mean((ridge_predict(fit, xhv.numpy()) - yhv.log().numpy()) ** 2))
        candidates.append((score, strength, fit))
    _, variance_ridge, fit = min(candidates, key=lambda v: v[0])
    weight = (fit["coef"] / fit["scale"][:, None]).T
    with torch.no_grad():
        head.weight.copy_(torch.as_tensor(weight))
        head.bias.copy_(torch.as_tensor(fit["intercept"] - fit["center"] @ weight.T))
    head.eval()

    def predict_var(features):
        with torch.no_grad():
            latent = head(torch.as_tensor(features, dtype=torch.float64)).clamp(-25, 12).exp().numpy()
        return np.c_[np.full((len(features), study.n), CAL_SIGMA ** 2), CAL_SIGMA ** 2 * latent]

    var_train, var_val, var_test = [predict_var(d["next_features"]) for d in [train, validation, test]]
    fixed_unit = var_train.mean(axis=0) / CAL_SIGMA ** 2

    def bias_features(data):
        interaction = (data["current_features"][:, :, None] * data["xi"][:, None, :]).reshape(len(data["z"]), -1)
        return np.c_[data["z"], data["xi"], interaction]

    x_train, x_val, x_test = [bias_features(d) for d in [train, validation, test]]
    yscale = np.maximum(train["error_mean"].std(axis=0), 1e-4)
    ridge_grid = [1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.]
    validation_scores = []
    for ridge in ridge_grid:
        model = ridge_fit(x_train, train["error_mean"], ridge=ridge)
        pred = ridge_predict(model, x_val)
        score = float(np.mean(((validation["error_mean"] - pred) / yscale) ** 2))
        validation_scores.append({"ridge": ridge, "standardized_mse": score})
    ridge = min(validation_scores, key=lambda row: row["standardized_mse"])["ridge"]
    bias = ridge_fit(x_train, train["error_mean"], ridge=ridge)
    d_train = train["error_mean"] - ridge_predict(bias, x_train)
    d_val = validation["error_mean"] - ridge_predict(bias, x_val)
    d_test = test["error_mean"] - ridge_predict(bias, x_test)

    # The max on a held-out calibration split is an empirical envelope over
    # this tested region, not a theorem-level uniform bound.
    d_bound = np.max(np.abs(d_val), axis=0)
    d_bound_p95 = np.quantile(np.abs(d_val), .95, axis=0)

    model = {
        "bias_center": bias["center"], "bias_scale": bias["scale"],
        "bias_coef": bias["coef"], "bias_intercept": bias["intercept"], "d_bound": d_bound,
        "d_bound_p95": d_bound_p95, "fixed_unit_cov": fixed_unit,
        "sigma_head_weight": head.weight.detach().numpy(),
        "sigma_head_bias": head.bias.detach().numpy(),
    }
    np.savez_compressed(model_file, **model)

    def report_block(name, values, pred_var, residual):
        pred = ridge_predict(bias, bias_features(values))
        abs_res = np.abs(residual)
        actual = values["variance_next"]
        ratio = np.maximum(pred_var[:, study.n:], 1e-15) / np.maximum(actual[:, study.n:], 1e-15)
        corr = []
        for j in range(study.h - study.n):
            if np.std(pred_var[:, study.n+j]) > 1e-15 and np.std(actual[:, study.n+j]) > 1e-15:
                from scipy.stats import spearmanr
                corr.append(float(spearmanr(pred_var[:, study.n+j], actual[:, study.n+j]).statistic))
        standardized = values["innovation_samples"][:, :, study.n:] / np.sqrt(pred_var[:, None, study.n:])
        return {
            "split": name,
            "count": int(len(residual)),
            "mean_model_rmse": float(np.sqrt(np.mean((values["error_mean"] - pred) ** 2))),
            "zero_model_rmse": float(np.sqrt(np.mean(values["error_mean"] ** 2))),
            "residual_norm_quantiles": np.quantile(np.linalg.norm(residual, axis=1), [0.5, .9, .95, .99]).tolist(),
            "residual_max_norm": float(np.max(np.linalg.norm(residual, axis=1))),
            "residual_component_p95": np.quantile(abs_res, .95, axis=0).tolist(),
            "residual_component_max": np.max(abs_res, axis=0).tolist(),
            "latent_log_variance_rmse": float(np.sqrt(np.mean(np.log(ratio) ** 2))),
            "latent_coordinate_spearman_median": float(np.median(corr)) if corr else None,
            "latent_variance_trace_cv": float(pred_var[:, study.n:].sum(axis=1).std() /
                                               pred_var[:, study.n:].sum(axis=1).mean()),
            "latent_95pct_marginal_coverage_gaussian": float(np.mean(np.abs(standardized) <= norm.ppf(.975))),
        }

    reports = {
        "calibration_version": 2,
        "purpose": "Separate the conditional mean-model mismatch from the one-step process-noise innovation covariance.",
        "sigma_evaluation_point": "features of the deterministic nominal next state xbar_{k+1}",
        "bias_features": "standardized [z_k, xi_k, feature(x_k) tensor xi_k]",
        "heldout_envelope": "componentwise maximum of conditional-mean prediction error on validation anchors; empirical over the calibrated region",
        "selected_bias_ridge": ridge,
        "bias_validation_grid": validation_scores,
        "model_train": report_block("train", train, var_train, d_train),
        "model_validation": report_block("validation", validation, var_val, d_val),
        "model_test": report_block("test", test, var_test, d_test),
        "fixed_covariance": {
            "calibration_sigma": CAL_SIGMA,
            "fixed_unit_trace": float(fixed_unit.sum()),
            "dynamic_train_trace_quantiles": np.quantile(var_train[:, study.n:].sum(axis=1), [0, .1, .5, .9, 1]).tolist(),
            "dynamic_train_trace_cv": float(var_train[:, study.n:].sum(axis=1).std() /
                                             var_train[:, study.n:].sum(axis=1).mean()),
        },
        "variance_head_ridge": variance_ridge,
        "variance_validation_grid": [{"ridge": r, "log_mse": s} for s, r, _ in candidates],
    }
    save_json(report_file, reports)
    study.head.load_state_dict(head.state_dict())
    return model


if __name__ == "__main__":
    study = Study(BASE)
    study.load_head()
    try:
        prepare_models(study)
        print(json.dumps({"stage": "prepare", "report": str(OUT / "calibration_report.json")}))
    finally:
        study.system.close()
