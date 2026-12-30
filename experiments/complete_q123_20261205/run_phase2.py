"""Reproducible Phase 2 training and ten-seed prototype evaluation."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter

for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
from scipy.stats import norm
import torch
from threadpoolctl import threadpool_limits
import yaml

from envs import ScalarPlant, bounded_noise, make_dataset
from models import NumpyModel, NumpyCovariance
from controllers import KMPC, OneStepFilter, terminal_pair, OODEstimator
from training import train_task, load_mean, load_head, write_json
from interior_metrics import interior_moments


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT/"results"/"phase2_v2"


def prepare_data(config):
    OUTPUT.mkdir(parents=True, exist_ok=True)
    snapshot = yaml.safe_dump(config, sort_keys=False)
    config_hash = hashlib.sha256(snapshot.encode()).hexdigest()
    if (OUTPUT/"config.yaml").exists():
        existing = (OUTPUT/"config.yaml").read_text()
        if existing != snapshot:
            old_config = yaml.safe_load(existing)
            new_config = yaml.safe_load(snapshot)
            recorded_defaults = {
                "training": ("gradient_clip_norm",),
                "prototype": ("curvature_audit_dimensions", "control_model_seed"),
                "baseline_tuning": ("DKUC_structure", "tube_calibration", "eso_update_gain"),
            }
            for section, keys in recorded_defaults.items():
                for key in keys:
                    old_config[section].pop(key, None)
                    new_config[section].pop(key, None)
            immutable = ("training", "prototype", "systems", "physics")
            if any(old_config[key] != new_config[key] for key in immutable):
                raise ValueError("Existing model/data run has different training or plant parameters")
            (OUTPUT/"config.training_launch.yaml").write_text(existing)
            write_json(OUTPUT/"config_annotation.json",
                       dict(reason="Version runtime/control annotations; trained data and model parameters unchanged",
                            previous_sha256=hashlib.sha256(existing.encode()).hexdigest(),
                            current_sha256=config_hash))
    (OUTPUT/"config.yaml").write_text(snapshot)
    write_json(OUTPUT/"provenance.json", dict(config_sha256=config_hash,
        source_sha256=hashlib.sha256((ROOT/"inputs/source.tex").read_bytes()).hexdigest(),
        phase=2, final_mc_runs_authorized=False, training_threads=config["runtime"]["training_num_threads"],
        training_workers=config["runtime"]["training_workers"]))
    for name in ("duffing", "pendulum"):
        plant = ScalarPlant(name, config["systems"][name])
        for split, seed in config["training"]["split_seeds"].items():
            path = OUTPUT/"data"/(name+"_"+split+".npz")
            if path.exists():
                continue
            data = make_dataset(plant, config["prototype"]["trajectories"][split],
                                config["prototype"]["trajectory_steps"],
                                plant.config["train_sigma"], seed)
            path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(path, **data)
            print("DATA", name, split, "valid", int(data["valid"].sum()),
                  "terminations", int(data["terminated_episodes"]), flush=True)


def train(config):
    seeds = config["training"]["model_seeds"]
    tasks = [(str(OUTPUT), system, mode, seed, config)
             for system in ("duffing", "pendulum")
             for mode in ("bilinear", "control-lifted") for seed in seeds]
    tasks += [(str(OUTPUT), system, "linear", seed, config)
              for system in ("duffing", "pendulum")
              for seed in config["prototype"]["training_seeds"]]
    with ProcessPoolExecutor(max_workers=config["runtime"]["training_workers"]) as pool:
        futures = [pool.submit(train_task, *task) for task in tasks]
        for future in futures:
            future.result()


def contexts(dataset, horizon=10, maximum=256):
    records = []
    for episode in range(len(dataset["states"])):
        for start in range(0, dataset["valid"].shape[1]-horizon+1, horizon):
            if dataset["valid"][episode, start:start+horizon].all():
                records.append((dataset["states"][episode, start],
                                dataset["controls"][episode, start:start+horizon],
                                dataset["states"][episode, start+1:start+horizon+1]))
    chosen = np.linspace(0, len(records)-1, min(maximum, len(records)), dtype=int)
    return [np.stack([records[i][j] for i in chosen]) for j in range(3)]


def gaussian_scores(error, covariance):
    chol = np.linalg.cholesky(covariance)
    white = np.linalg.solve(chol, error[..., None])[..., 0]
    nll = 0.5*(np.sum(white**2, axis=-1)
               + 2*np.log(np.diagonal(chol, axis1=-2, axis2=-1)).sum(-1)
               + error.shape[-1]*np.log(2*np.pi))
    std = np.sqrt(np.maximum(np.diagonal(covariance, axis1=-2, axis2=-1), 0))
    return float(nll.mean()), float((np.abs(error) <= norm.ppf(0.975)*std).mean())


def representation_metrics(system, mode, config):
    with np.load(OUTPUT/"data"/(system+"_test.npz")) as source:
        dataset = dict(source)
    x, actions, truth = contexts(dataset)
    records = []
    for seed in config["prototype"]["training_seeds"]:
        folder = OUTPUT/"models"/system/mode/str(seed)
        mean = load_mean(folder/"mean.pt")
        for kind in ("JacBlock", "DiagCov", "BB-Chol", "ConstCov", "E2E-NLL"):
            chosen = mean
            if kind == "ConstCov":
                with np.load(folder/"ConstCov.npz") as saved:
                    head = NumpyCovariance(constant=saved["covariance"])
            elif kind == "E2E-NLL":
                chosen = load_mean(folder/"E2E"/"mean.pt")
                head = NumpyCovariance(load_head(folder/"E2E", chosen, "JacBlock", config))
            else:
                head = NumpyCovariance(load_head(folder, mean, kind, config))
            nm = NumpyModel(chosen)
            z = nm.lift(x)
            covariance = np.zeros((len(x), nm.h, nm.h))
            for k in range(actions.shape[1]):
                following = nm.predict(z, actions[:, k])
                jac = nm.state_jacobian(z, actions[:, k])
                noise, _ = head.evaluate(nm, z, actions[:, k], following)
                covariance = jac @ covariance @ np.swapaxes(jac, -1, -2) + noise
                covariance = (covariance+np.swapaxes(covariance, -1, -2))/2
                z = following
                if k+1 in (1, 3, 5, 10):
                    error = nm.lift(truth[:, k])-z
                    lifted_nll, lifted_picp = gaussian_scores(error, covariance)
                    physical_nll, physical_picp = gaussian_scores(error[:, :nm.n], covariance[:, :nm.n, :nm.n])
                    records.append(dict(system=system, mode=mode, seed=seed, method=kind,
                                        horizon=k+1, rmse=float(np.sqrt(np.mean(error[:, :nm.n]**2))),
                                        physical_nll=physical_nll, physical_picp95=physical_picp,
                                        lifted_nll=lifted_nll, lifted_picp95=lifted_picp,
                                        contexts=len(x)))
    # Each ensemble member has its own learned coordinates. Report the physical
    # predictive ensemble distribution, where all members share the same units.
    models = [NumpyModel(load_mean(OUTPUT/"models"/system/mode/str(seed)/"mean.pt"))
              for seed in config["training"]["model_seeds"]]
    states = [model.lift(x) for model in models]
    for k in range(actions.shape[1]):
        states = [model.predict(z, actions[:, k]) for model, z in zip(models, states)]
        physical = np.stack([z[:, :2] for z in states])
        average = physical.mean(0)
        centered = physical-average
        covariance = np.einsum("bni,bnj->nij", centered, centered)/(len(models)-1)
        # Spread alone is reported; the tiny floor only defines a finite density.
        covariance += 1e-10*np.eye(2)
        if k+1 in (1, 3, 5, 10):
            error = truth[:, k]-average
            nll, picp = gaussian_scores(error, covariance)
            records.append(dict(system=system, mode=mode, seed="ensemble5", method="DK-Ensemble",
                                horizon=k+1, rmse=float(np.sqrt(np.mean(error**2))),
                                physical_nll=nll, physical_picp95=picp, contexts=len(x)))
    return records


def simulate(controller, plant, seed, sigma, steps, reference):
    rng = np.random.default_rng(seed)
    noise = bounded_noise(rng, (steps, 2), sigma)
    states = [reference[0].copy()]
    actions, timing, qp_timing, shifts, slack, iterations, retries = [], [], [], [], [], [], []
    filter_restorations = 0
    controller.reset()
    failure = None
    for k in range(steps):
        try:
            action = controller.compute(states[-1], reference[k:k+controller.H+1])
            following = plant.step(states[-1], action, noise[k])
            if not np.isfinite(following).all() or np.max(np.abs(following)) > 100:
                raise FloatingPointError("physical trajectory diverged")
        except Exception as error:
            failure = "%s: %s" % (type(error).__name__, error)
            break
        states.append(following)
        actions.append(action)
        timing.append(controller.info["total_ms"])
        qp_timing.append(controller.info["qp_ms"])
        shifts.append(controller.info["shift"])
        slack.append(controller.info["slack_max"])
        iterations.append(controller.info["iterations"])
        retries.append(controller.info.get("retries", 0))
        filter_restorations += int(controller.info.get("hard_filter_infeasible", False))
    x = np.asarray(states)
    count = len(actions)
    error = x[1:]-reference[1:count+1]
    violation = np.maximum(x[1:] @ plant.Gamma.T-plant.gamma, 0)
    near = abs(reference[1:count+1, 0]) >= 0.9*plant.safe_high[0]
    interior = np.all((reference[1:count+1] > plant.safe_low+0.1*(plant.safe_high-plant.safe_low))
                      & (reference[1:count+1] < plant.safe_high-0.1*(plant.safe_high-plant.safe_low)), axis=-1)
    safe_any = (violation > 1e-8).any(axis=-1)
    outside_domain = ((x[1:] < plant.config["domain_low"])
                      | (x[1:] > plant.config["domain_high"])).any(axis=-1)
    metric = dict(seed=seed, sigma=sigma, completed_steps=count, planned_steps=steps,
                  failed=failure is not None, failure=failure,
                  rmse=float(np.sqrt(np.mean(error**2))) if count else None,
                  interior_rmse=float(np.sqrt(np.mean(error[interior]**2))) if interior.any() else None,
                  violation_pct=100*float(safe_any.mean()) if count else None,
                  near_boundary_violation_pct=100*float(safe_any[near].mean()) if near.any() else None,
                  near_boundary_steps=int(near.sum()), max_violation=float(violation.max()) if count else None,
                  slack_active_pct=100*float((np.asarray(slack)>1e-6).mean()) if count else None,
                  saturation_pct=100*float((np.abs(actions)>=0.999*plant.limit).any(axis=-1).mean()) if count else None,
                  mean_iterations=float(np.mean(iterations)) if count else None)
    metric["qp_retries"] = int(sum(retries))
    metric["hard_filter_infeasible_steps"] = filter_restorations
    metric["hard_filter_infeasible_pct"] = 100*filter_restorations/count if count else None
    metric["outside_training_domain_pct"] = 100*float(outside_domain.mean()) if count else None
    metric.update(interior_moments(x, reference, plant.safe_low, plant.safe_high, controller.H))
    arrays = dict(states=x, controls=np.asarray(actions), reference=reference[:count+1],
                  shift=np.asarray(shifts), noise=noise[:count], total_ms=np.asarray(timing),
                  qp_ms=np.asarray(qp_timing))
    return metric, arrays


def make_controller(method, model, head, plant, config, horizon=None, risk=None,
                    quantile="gaussian", alpha=None, baseline_options=None):
    settings = dict(config["controller"])
    if alpha is not None:
        settings["alpha_ewma"] = alpha
    kwargs = dict(horizon=horizon, risk=risk, quantile=quantile)
    if method == "Det-KMPC+Filter":
        nominal = KMPC(model, head, plant, settings, deterministic=True, **kwargs)
        return OneStepFilter(nominal, head, risk or settings["risk_per_face"])
    if method == "Tube-KMPC":
        # Calibrate an offline fixed box-tube margin from the independent
        # validation residual envelope, rather than deployment/test noise.
        with np.load(OUTPUT/"data"/(plant.name+"_validation.npz")) as val:
            valid = val["valid"]
            x, u, y = val["states"][:, :-1][valid], val["controls"][valid], val["states"][:, 1:][valid]
        residual = y-model.predict(model.lift(x), u)[:, :model.n]
        tuned = OUTPUT/"baseline_tuning.json"
        selection = json.loads(tuned.read_text()).get(plant.name, {}) if tuned.exists() else {}
        selection.update(baseline_options or {})
        tube_quantile = selection.get("tube_quantile", 0.995)
        bound = np.quantile(np.abs(residual), tube_quantile, axis=0)
        pair = terminal_pair(model, np.diag(plant.config["q_diagonal"]), np.diag(plant.config["r_diagonal"]))
        acl = pair["Ax"]+pair["Bx"]@pair["Kx"]
        radius = np.zeros(model.n)
        power = np.eye(model.n)
        for _ in range(300):
            radius += np.abs(power) @ bound
            power = acl @ power
        return KMPC(model, head, plant, settings, fixed_margin=np.abs(plant.Gamma)@radius,
                    deterministic=True, **kwargs)
    tuned = OUTPUT/"baseline_tuning.json"
    selection = json.loads(tuned.read_text()).get(plant.name, {}) if tuned.exists() else {}
    selection.update(baseline_options or {})
    return KMPC(model, head, plant, settings,
                deterministic=method in ("Det-KMPC", "DKUC", "ESO-KMPC"),
                ood=method == "CC-KMPC", eso=method == "ESO-KMPC",
                eso_gain=selection.get("eso_gain", 0.2), **kwargs)


def control_metrics(system, mode, config):
    plant = ScalarPlant(system, config["systems"][system])
    seed = config["prototype"]["training_seeds"][0]  # Predeclared model; no test-based selection.
    folder = OUTPUT/"models"/system/mode/str(seed)
    mean = load_mean(folder/"mean.pt")
    model = NumpyModel(mean)
    head = NumpyCovariance(load_head(folder, mean, "JacBlock", config))
    records = []
    methods = ("CC-KMPC", "CC-KMPC-without-OOD", "Det-KMPC", "Det-KMPC+Filter",
               "DKUC", "Tube-KMPC", "ESO-KMPC")
    steps = config["prototype"]["evaluation_steps"]
    H = plant.config.get("horizon", config["controller"]["horizon"])
    reference = plant.reference(steps+H+1)
    for multiplier in config["evaluation"]["noise_multipliers"]:
        for method in methods:
            baseline_model = model
            if method in ("DKUC", "Tube-KMPC", "ESO-KMPC"):
                baseline_model = NumpyModel(load_mean(OUTPUT/"models"/system/"linear"/str(seed)/"mean.pt"))
            controller = make_controller(method, baseline_model, head, plant, config)
            for mc_seed in config["evaluation"]["prototype_mc_seeds"]:
                metric, arrays = simulate(controller, plant, mc_seed,
                                           plant.config["train_sigma"]*multiplier, steps, reference)
                metric.update(system=system, mode=mode, method=method, noise_multiplier=multiplier)
                records.append(metric)
                if mc_seed == config["evaluation"]["prototype_mc_seeds"][0]:
                    path = OUTPUT/"traces"/system/mode/("%s_%gx.npz" % (method, multiplier))
                    path.parent.mkdir(parents=True, exist_ok=True)
                    np.savez_compressed(path, **arrays)
            print("CONTROL", system, mode, multiplier, method, flush=True)
            write_json(OUTPUT/("control_"+system+"_"+mode+".json"), records)
    return records


def timing_benchmark(system, mode, config, method="CC-KMPC"):
    """A separate warmed, single-thread benchmark after all training is done."""
    plant = ScalarPlant(system, config["systems"][system])
    folder = OUTPUT/"models"/system/mode/str(config["prototype"]["training_seeds"][0])
    mean = load_mean(folder/"mean.pt")
    nm = NumpyModel(mean)
    if method in ("DKUC", "Tube-KMPC", "ESO-KMPC"):
        nm = NumpyModel(load_mean(OUTPUT/"models"/system/"linear"/"11"/"mean.pt"))
    controller = make_controller(method, nm,
        NumpyCovariance(load_head(folder, mean, "JacBlock", config)), plant, config)
    reference = plant.reference(401+controller.H)
    x = reference[0].copy()
    for k in range(25):
        u = controller.compute(x, reference[k:k+controller.H+1])
        x = plant.step(x, u)
    complete, qp = [], []
    filter_infeasible = 0
    for k in range(300):
        u = controller.compute(x, reference[k:k+controller.H+1])
        complete.append(controller.info["total_ms"])
        qp.append(controller.info["qp_ms"])
        filter_infeasible += int(controller.info.get("hard_filter_infeasible", False))
        x = plant.step(x, u)
    def stats(values):
        return dict(mean=float(np.mean(values)), std=float(np.std(values)),
                    p95=float(np.quantile(values, 0.95)), samples=len(values))
    solver = controller.nominal.qp if isinstance(controller, OneStepFilter) else controller.qp
    return dict(system=system, mode=mode, method=method, complete_step_ms=stats(complete),
                qp_update_solve_ms=stats(qp), solver_setup_count=controller.qp.setup_count,
                nominal_solver_setup_count=solver.setup_count,
                hard_filter_infeasible_steps=filter_infeasible,
                cpu=subprocess.run(["lscpu"], capture_output=True, text=True).stdout,
                threadpool_info=__import__("threadpoolctl").threadpool_info(),
                load_average=os.getloadavg(), training_processes_running=False,
                benchmark_scope="warmed nominal deterministic reference replay; simulation outside timer")


def aggregate(records):
    groups = {}
    for row in records:
        key = (row["system"], row["mode"], row["method"], row["noise_multiplier"])
        groups.setdefault(key, []).append(row)
    result = []
    for key, rows in groups.items():
        item = dict(zip(("system", "mode", "method", "noise_multiplier"), key))
        item["seeds"] = len(rows)
        item["failed_episodes"] = sum(r["failed"] for r in rows)
        for metric in ("rmse", "interior_rmse", "violation_pct", "near_boundary_violation_pct",
                       "max_violation", "slack_active_pct", "saturation_pct",
                       "outside_training_domain_pct", "hard_filter_infeasible_pct"):
            values = [r[metric] for r in rows if r.get(metric) is not None]
            item[metric+"_mean"] = float(np.mean(values)) if values else None
            item[metric+"_std"] = float(np.std(values)) if values else None
        for metric in ("standard_interior_rmse", "deep_interior_rmse",
                       "standard_interior_angle_rmse", "standard_interior_velocity_rmse",
                       "deep_interior_angle_rmse", "deep_interior_velocity_rmse"):
            values=[r[metric] for r in rows if r.get(metric) is not None]
            item[metric+"_mean"]=float(np.mean(values)) if values else None
            item[metric+"_std"]=float(np.std(values)) if values else None
        result.append(item)
    return result


def evaluate(config):
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        representation, control, timings = [], [], []
        with ProcessPoolExecutor(max_workers=2) as pool:
            futures = [pool.submit(evaluate_case, system, mode, config)
                       for system in ("duffing", "pendulum")
                       for mode in ("bilinear", "control-lifted")]
            for future in as_completed(futures):
                representation_rows, control_rows = future.result()
                representation += representation_rows
                control += control_rows
                write_json(OUTPUT/"representation.json", representation)
                write_json(OUTPUT/"control_summary.json", aggregate(control))
        write_json(OUTPUT/"control_all_seeds.json", control)
        for system in ("duffing", "pendulum"):
            for mode in ("bilinear", "control-lifted"):
                timings.append(timing_benchmark(system, mode, config))
        write_json(OUTPUT/"timing.json", timings)
        return representation, control


def evaluate_case(system, mode, config):
    torch.set_num_threads(1)
    return representation_metrics(system, mode, config), control_metrics(system, mode, config)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=("data", "train", "calibrate", "diagnostics",
                                          "sensitivity", "evaluate", "all"), default="all")
    args = parser.parse_args()
    config = yaml.safe_load((ROOT/"configs/initial.yaml").read_text())
    if args.stage in ("data", "train", "all"):
        prepare_data(config)
    if args.stage in ("train", "all"):
        train(config)
    if args.stage in ("calibrate", "all"):
        from diagnostics import validation_task_sweep
        selected = validation_task_sweep(OUTPUT, config, simulate, make_controller)
        print("VALIDATION_SELECTED", selected, flush=True)
    if (OUTPUT/"selected_task.json").exists():
        selected = json.loads((OUTPUT/"selected_task.json").read_text())
        config["systems"]["pendulum"].update(
            reference_angle_amplitude=selected["amplitude"],
            input_limits=[selected["torque"]], horizon=selected["horizon"])
    if args.stage in ("diagnostics", "all"):
        from diagnostics import dare_audit, curvature_audit
        for system in ("duffing", "pendulum"):
            for mode in ("bilinear", "control-lifted"):
                dare_audit(OUTPUT, system, mode, config)
                curvature_audit(OUTPUT, system, mode, config)
    if args.stage in ("evaluate", "all"):
        evaluate(config)
    if args.stage in ("sensitivity", "all"):
        from diagnostics import sensitivity
        for system in ("duffing", "pendulum"):
            for mode in ("bilinear", "control-lifted"):
                sensitivity(OUTPUT, system, mode, config, simulate, make_controller)


if __name__ == "__main__":
    main()
