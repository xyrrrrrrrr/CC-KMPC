"""Panda Phase 2.5: physical torque, full-scale splits, validation and ten seeds."""

import os
for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[variable] = "1"

import argparse
import copy
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
from time import perf_counter
import numpy as np
import torch
from threadpoolctl import threadpool_limits
import yaml
from envs import PandaPlant, bounded_noise
from models import NumpyModel, NumpyCovariance
from controllers import KMPC, OneStepFilter, terminal_pair
from training import train_mean, train_head, load_mean, load_head, write_json
from panda_qp_units import FixedInputUnits, DirectHardQP, StrictCertificateOSQP, prepare

ROOT = Path(__file__).resolve().parent
OUT = ROOT/"results/phase2_5_panda"
REPORT = ROOT/"reports/phase2_5"
METHODS = ("CC-KMPC", "CC-KMPC-without-OOD", "Det-KMPC", "Det-KMPC+Filter",
           "DKUC", "Tube-KMPC", "ESO-KMPC")


def initial_config():
    return yaml.safe_load((ROOT/"configs/phase2_5_panda.yaml").read_text())


class PandaCoordinates:
    def __init__(self, config, task_bounds=None):
        self.config = copy.deepcopy(config)
        self.physics = PandaPlant(config)
        self.name, self.n, self.m, self.dt = "franka", 14, 7, config["dt"]
        self.offset = np.r_[config["home_q"], np.zeros(7)]
        self.scale = np.asarray(config["torque_scale"])
        self.limit = np.asarray(config["input_limits"])/self.scale
        self.config["r_diagonal"] = (np.asarray(config["r_diagonal"])*self.scale**2).tolist()
        self.safe_low = np.asarray((task_bounds or config)["safe_low"])
        self.safe_high = np.asarray((task_bounds or config)["safe_high"])
        self.Gamma = np.r_[np.eye(14), -np.eye(14)]
        self.gamma = np.r_[self.safe_high, -self.safe_low]

    def step(self, x, normalized_torque, noise=None):
        return self.physics.step(x+self.offset, normalized_torque*self.scale, noise)-self.offset

    def reference(self, task, steps, amplitude=1.0, frequency=1.0):
        reference, acceleration, targets = self.physics.reference(task, steps, amplitude, frequency)
        return reference-self.offset, acceleration, targets

    def close(self):
        self.physics.close()


def bootstrap():
    OUT.mkdir(parents=True, exist_ok=True)
    config = initial_config()
    plant = PandaPlant(config["systems"]["franka"])
    try:
        cfg = config["systems"]["franka"]
        mass, _ = plant.mass_coriolis(np.r_[cfg["home_q"], np.zeros(7)])
        scale = np.maximum(np.diag(mass), 0.01)
        cfg["torque_scale"] = scale.tolist()
        cfg["torque_scale_definition"] = "max(diag(M(home_q)),0.01); constant in all splits and methods"
        cfg["domain_low"] = [-0.60]*7+[-3.0]*7
        cfg["domain_high"] = [0.60]*7+[3.0]*7
        cfg["safe_low"] = (-np.r_[cfg["safe_angle_halfwidth"], cfg["safe_velocity_limits"]]).tolist()
        cfg["safe_high"] = np.r_[cfg["safe_angle_halfwidth"], cfg["safe_velocity_limits"]].tolist()
        cfg["horizon"] = 5
        config["training"]["batch_size"] = 512
        config["training"]["lambda_l2"] = 1e-5
        (OUT/"config.data_training.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
        write_json(OUT/"torque_units.json", dict(scale=scale.tolist(),
                   physical_limits=cfg["input_limits"], normalized_limits=(np.asarray(cfg["input_limits"])/scale).tolist(),
                   R_physical=cfg["r_diagonal"], R_normalized=(np.asarray(cfg["r_diagonal"])*scale**2).tolist(),
                   state_offset=np.r_[cfg["home_q"], np.zeros(7)].tolist(),
                   reason="Use home inertia units to keep observed excitation order one rather than dividing tiny training torques by actuator maxima"))
        print("PANDA_UNITS", scale.tolist(), flush=True)
    finally:
        plant.close()


def collect_split(split, count, seed, config):
    path = OUT/"data"/(split+".npz")
    if path.exists():
        return json.loads(path.with_suffix(".json").read_text())
    cfg = config["systems"]["franka"]
    plant = PandaCoordinates(cfg)
    rng = np.random.default_rng(seed)
    steps = cfg["trajectory_steps"]
    states = np.zeros((count, steps+1, 14))
    controls, physical = np.zeros((count, steps, 7)), np.zeros((count, steps, 7))
    valid = np.zeros((count, steps), dtype=bool)
    cache, metadata = {}, []
    start = perf_counter()
    try:
        for ep in range(count):
            task = ("eight", "star", "eight", "star", "boundary")[ep % 5]
            amplitude = (0.6, 0.8, 1.0, 1.1)[ep % 4]
            frequency = (0.5, 0.8, 1.0)[(ep//4) % 3]
            key = (task, amplitude, frequency)
            cycle = int(round(1/(0.08*frequency*plant.dt)))
            if key not in cache:
                cache[key] = plant.reference(task, cycle+steps+2, amplitude, frequency)[:2]
            shift = int(rng.integers(cycle))
            refs, accelerations = [a[shift:shift+steps+1] for a in cache[key]]
            x = refs[0]+np.r_[rng.uniform(-0.02, 0.02, 7), rng.uniform(-0.03, 0.03, 7)]
            states[ep, 0] = x
            noise = bounded_noise(rng, (steps, 14), cfg["train_sigma"])
            exited = False
            for k in range(steps):
                torque = plant.physics.exploration_torque(x+plant.offset, refs[k]+plant.offset,
                                                         accelerations[k], rng, k*plant.dt)
                following = plant.step(x, torque/plant.scale, noise[k])
                states[ep, k+1], controls[ep, k], physical[ep, k] = following, torque/plant.scale, torque
                valid[ep, k] = True
                x = following
                if (not np.isfinite(x).all() or np.any(x < cfg["domain_low"])
                        or np.any(x > cfg["domain_high"])):
                    exited = True
                    break
            metadata.append(dict(task=task, amplitude=amplitude, frequency=frequency,
                                 phase_shift_steps=shift, completed_steps=k+1, domain_exit=exited))
            if (ep+1) % 25 == 0:
                print("DATA", split, ep+1, count, "seconds", round(perf_counter()-start, 1), flush=True)
    finally:
        plant.close()
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, states=states, controls=controls, physical_torque=physical,
                        valid=valid, seed=np.array(seed), sigma=np.array(cfg["train_sigma"]))
    info = dict(split=split, seed=seed, trajectories=count, steps=steps,
                valid_transitions=int(valid.sum()), domain_exits=sum(r["domain_exit"] for r in metadata),
                seconds=perf_counter()-start, torque_scale=cfg["torque_scale"], episodes=metadata,
                q_deviation_min=states[:, :-1][valid][:, :7].min(0).tolist(),
                q_deviation_max=states[:, :-1][valid][:, :7].max(0).tolist())
    write_json(path.with_suffix(".json"), info)
    return info


def load_data():
    result = {}
    for split in ("train", "validation", "test"):
        with np.load(OUT/"data"/(split+".npz")) as saved:
            result[split] = dict(saved)
    return result


def train_mode(mode, config):
    torch.set_num_threads(config["runtime"]["training_num_threads"])
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    dataset = load_data()
    folder = OUT/"models"/mode/"11"
    model = train_mean(folder, 14, 7, config["systems"]["franka"]["lifted_dimension"], mode,
                       11, dataset["train"], dataset["validation"], config)
    if mode != "linear":
        torch.manual_seed(11)
        train_head(folder, model, dataset["train"], dataset["validation"], config, "JacBlock")
    print("PANDA_TRAINED", mode, flush=True)


def run_data():
    if not (OUT/"config.data_training.yaml").exists():
        bootstrap()
    config = yaml.safe_load((OUT/"config.data_training.yaml").read_text())
    jobs = [(s, n, config["training"]["split_seeds"][s]+250, config)
            for s, n in config["systems"]["franka"]["trajectories"].items()]
    with ProcessPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(collect_split, *zip(*jobs)))
    write_json(OUT/"data_summary.json", results)


def run_train():
    config = yaml.safe_load((OUT/"config.data_training.yaml").read_text())
    modes = ["control-lifted", "bilinear", "linear"]
    with ProcessPoolExecutor(max_workers=2) as pool:
        list(pool.map(train_mode, modes, [config]*len(modes)))


def trained(mode, config):
    folder = OUT/"models"/mode/"11"
    mean = load_mean(folder/"mean.pt")
    head = None if mode == "linear" else NumpyCovariance(load_head(folder, mean, "JacBlock", config))
    return NumpyModel(mean), head


def metric_mean(metrics, field):
    values = [r[field] for r in metrics if r[field] is not None]
    return float(np.mean(values)) if values else None


def controller_factory(method, model, head, plant, config, options=None):
    settings = config["controller"]
    options = options or {}
    if method == "Det-KMPC+Filter":
        nominal = prepare(KMPC(model, head, plant, settings, deterministic=True))
        filtered = OneStepFilter(nominal, head, settings["risk_per_face"])
        filtered.qp = DirectHardQP(model.m, len(plant.gamma), settings["eps_abs"])
        filtered.restoration = FixedInputUnits(filtered.restoration)
        filtered.restoration.inner.solver_factory = StrictCertificateOSQP
        return filtered
    if method == "Tube-KMPC":
        with np.load(OUT/"data/validation.npz") as data:
            valid = data["valid"]
            x, u, y = data["states"][:, :-1][valid], data["controls"][valid], data["states"][:, 1:][valid]
        residual = y-model.predict(model.lift(x), u)[:, :14]
        bound = np.quantile(np.abs(residual), options.get("tube_quantile", 0.995), axis=0)
        pair = terminal_pair(model, np.diag(plant.config["q_diagonal"]), np.diag(plant.config["r_diagonal"]))
        acl = pair["Ax"]+pair["Bx"]@pair["Kx"]
        radius, power = np.zeros(14), np.eye(14)
        for _ in range(300):
            radius += np.abs(power)@bound
            power = acl@power
        return prepare(KMPC(model, head, plant, settings, deterministic=True,
                           fixed_margin=np.abs(plant.Gamma)@radius))
    return prepare(KMPC(model, head, plant, settings, deterministic=method in ("Det-KMPC", "DKUC", "ESO-KMPC"),
                eso=method == "ESO-KMPC", eso_gain=options.get("eso_gain", 0.2), ood=method == "CC-KMPC"))


def simulate(controller, plant, reference, seed, sigma, steps):
    controller.reset()
    noise = bounded_noise(np.random.default_rng(seed), (steps, 14), sigma)
    states, controls, shifts, timing, qp_ms = [reference[0].copy()], [], [], [], []
    slack, iterations, retries, restorations = [], [], [], []
    failure = None
    for k in range(steps):
        try:
            u = controller.compute(states[-1], reference[k:k+controller.H+1])
            if controller.info["total_ms"] > 250:
                raise TimeoutError("prototype step exceeded uniform 250 ms computational budget")
            following = plant.step(states[-1], u, noise[k])
            if not np.isfinite(following).all() or np.max(np.abs(following)) > 100:
                raise FloatingPointError("physical state diverged")
        except Exception as error:
            failure = "%s: %s" % (type(error).__name__, error)
            break
        states.append(following); controls.append(u)
        timing.append(controller.info["total_ms"]); qp_ms.append(controller.info["qp_ms"])
        shifts.append(controller.info["shift"])
        slack.append(controller.info["slack_max"]); iterations.append(controller.info["iterations"])
        retries.append(controller.info.get("retries", 0))
        restorations.append(controller.info.get("hard_filter_infeasible", False))
        if np.any(following < plant.config["domain_low"]) or np.any(following > plant.config["domain_high"]):
            failure = "OperatingDomainExit: first exit from the declared physical compact operating domain"
            break
    n = len(controls)
    x, u = np.asarray(states), np.asarray(controls).reshape(-1, 7)
    error = x[1:]-reference[1:n+1]
    violation = np.maximum(x[1:]@plant.Gamma.T-plant.gamma, 0)
    any_violation = (violation > 1e-8).any(-1)
    half = (plant.safe_high[:7]-plant.safe_low[:7])/2
    center = (plant.safe_high[:7]+plant.safe_low[:7])/2
    normalized_ref = np.abs((reference[1:n+1, :7]-center)/half)
    near = np.any(normalized_ref >= 0.9, axis=-1)
    interior = np.all(normalized_ref <= 0.8, axis=-1)
    outside = np.any((x[1:] < plant.config["domain_low"]) | (x[1:] > plant.config["domain_high"]), axis=-1)
    def mean(values):
        return float(np.mean(values)) if len(values) else None
    metric = dict(seed=seed, sigma=sigma, planned_steps=steps, completed_steps=n, failed=failure is not None,
                  failure=failure, rmse=float(np.sqrt(np.mean(error**2))) if n else None,
                  termination_policy="uniform_first_operating_domain_exit_or_250ms_step_budget",
                  solver_backend=("direct_hard7_strict_certificate_restoration_eps1e-8" if isinstance(controller, OneStepFilter)
                                  else "fixed_D_iteration_adaptive_rho25_eps1e-8"),
                  angle_rmse=float(np.sqrt(np.mean(error[:, :7]**2))) if n else None,
                  velocity_rmse=float(np.sqrt(np.mean(error[:, 7:]**2))) if n else None,
                  angle_rmse_per_axis=np.sqrt(np.mean(error[:, :7]**2, axis=0)).tolist() if n else None,
                  interior_rmse=float(np.sqrt(np.mean(error[interior]**2))) if interior.any() else None,
                  violation_pct=100*mean(any_violation) if n else None,
                  near_boundary_violation_pct=100*mean(any_violation[near]) if near.any() else None,
                  near_boundary_steps=int(near.sum()), max_violation=float(violation.max()) if n else None,
                  outside_training_domain_pct=100*mean(outside) if n else None,
                  saturation_pct=100*mean(np.any(np.abs(u) >= 0.999*plant.limit, axis=-1)) if n else None,
                  slack_active_pct=100*mean(np.asarray(slack)>1e-6) if n else None,
                  hard_filter_infeasible_pct=100*mean(restorations) if n else None,
                  qp_retries=int(sum(retries)), mean_qp_iterations=mean(iterations),
                  actual_control_ms_mean=mean(timing))
    arrays = dict(states=x, controls=u, reference=reference[:n+1], noise=noise[:n],
                  shift=np.asarray(shifts), total_ms=np.asarray(timing), qp_ms=np.asarray(qp_ms))
    return metric, arrays


def prediction_audit(config):
    with np.load(OUT/"data/test.npz") as source:
        data = dict(source)
    contexts = []
    for ep in range(len(data["valid"])):
        for start in range(0, data["valid"].shape[1]-10+1, 10):
            if data["valid"][ep, start:start+10].all():
                contexts.append((ep, start))
    indices = np.linspace(0, len(contexts)-1, min(256, len(contexts)), dtype=int)
    contexts = [contexts[i] for i in indices]
    x = np.stack([data["states"][ep, k] for ep, k in contexts])
    actions = np.stack([data["controls"][ep, k:k+10] for ep, k in contexts])
    truth = np.stack([data["states"][ep, k+1:k+11] for ep, k in contexts])
    rows = []
    for mode in ("control-lifted", "bilinear", "linear"):
        model, head = trained(mode, config)
        z = model.lift(x)
        covariance = np.zeros((len(x), model.h, model.h))
        for k in range(10):
            following = model.predict(z, actions[:, k])
            if head is not None:
                jac = model.state_jacobian(z, actions[:, k])
                process, _ = head.evaluate(model, z, actions[:, k], following)
                covariance = jac@covariance@np.swapaxes(jac, -1, -2)+process
            z = following
            if k+1 in (1, 5, 10):
                error = truth[:, k]-z[:, :14]
                row = dict(mode=mode, horizon=k+1, contexts=len(x),
                           rmse=float(np.sqrt(np.mean(error**2))),
                           angle_rmse=float(np.sqrt(np.mean(error[:, :7]**2))),
                           velocity_rmse=float(np.sqrt(np.mean(error[:, 7:]**2))))
                if head is not None:
                    physical = covariance[:, :14, :14]
                    std = np.sqrt(np.maximum(np.diagonal(physical, axis1=-2, axis2=-1), 0))
                    row["physical_picp95"] = float((np.abs(error) <= 1.95996398454*std).mean())
                    chol = np.linalg.cholesky(physical)
                    white = np.linalg.solve(chol, error[..., None])[..., 0]
                    row["physical_nll"] = float(np.mean(0.5*(np.sum(white**2, axis=-1)
                        + 2*np.log(np.diagonal(chol, axis1=-2, axis2=-1)).sum(-1)+14*np.log(2*np.pi))))
                rows.append(row)
    write_json(OUT/"prediction_audit.json", rows)
    return rows


def run_validation():
    config = yaml.safe_load((OUT/"config.data_training.yaml").read_text())
    if (OUT/"model_tuning_selected.json").exists():
        config["selected_model_hyperparameters"] = json.loads((OUT/"model_tuning_selected.json").read_text())
    config["controller"]["panda_qp_input_units"] = "xi=D*y; fixed offline D from nominal diagonal horizon curvature; objective, physical constraints, weights and tolerances unchanged"
    config["controller"]["panda_osqp_adaptive_rho"] = True
    config["controller"]["panda_osqp_adaptive_rho_interval"] = 25
    cfg, settings = config["systems"]["franka"], config["panda_prototype"]
    model, head = trained("control-lifted", config)
    plant = PandaCoordinates(cfg)
    candidates, choices, references = [], {}, {}
    try:
        for task in ("eight", "star"):
            reference, acceleration, _ = plant.reference(task, config["prototype"]["evaluation_steps"]+6)
            physical = reference+plant.offset
            torques = []
            for x, ddq in zip(physical, acceleration):
                mass, coriolis = plant.physics.mass_coriolis(x)
                torques.append(mass@ddq+coriolis)
            torques = np.asarray(torques)
            ratios = (np.max(np.abs(torques), axis=0)/np.asarray(cfg["input_limits"])).tolist()
            bounds_geometry = dict(reference_q_min=reference[:, :7].min(0).tolist(),
                                   reference_q_max=reference[:, :7].max(0).tolist(),
                                   reference_velocity_max_abs=np.abs(reference[:, 7:]).max(0).tolist(),
                                   required_torque_peak_nm=np.abs(torques).max(0).tolist(),
                                   required_torque_limit_fraction=ratios,
                                   reference_torque_feasible=max(ratios) < 0.95)
            rows = []
            for margin in settings["position_margin_candidates_rad"]:
                low = np.r_[reference[:, :7].min(0)-margin,
                            -np.abs(reference[:, 7:]).max(0)-settings["velocity_margin_rads"]]
                high = np.r_[reference[:, :7].max(0)+margin,
                             np.abs(reference[:, 7:]).max(0)+settings["velocity_margin_rads"]]
                plant.safe_low, plant.safe_high, plant.gamma = low, high, np.r_[high, -low]
                controller = controller_factory("Det-KMPC", model, head, plant, config)
                metrics = [simulate(controller, plant, reference, seed, cfg["train_sigma"], settings["validation_steps"])[0]
                           for seed in settings["validation_noise_seeds"]]
                near_values = [r["near_boundary_violation_pct"] for r in metrics if r["near_boundary_violation_pct"] is not None]
                row = dict(task=task, position_margin_rad=margin, sigma=cfg["train_sigma"],
                           safe_low=low.tolist(), safe_high=high.tolist(),
                           near_boundary_violation_pct=float(np.mean(near_values)) if near_values else None,
                           violation_pct=metric_mean(metrics, "violation_pct"),
                           rmse=metric_mean(metrics, "rmse"),
                           failed_episodes=sum(r["failed"] for r in metrics),
                           seed_metrics=metrics,
                           validation_seeds=settings["validation_noise_seeds"], **bounds_geometry)
                rows.append(row); candidates.append(row)
                write_json(OUT/"task_validation_candidates.json", candidates)
                print("PANDA_VALIDATE", task, margin, row["near_boundary_violation_pct"], row["failed_episodes"], flush=True)
            eligible = [r for r in rows if not r["failed_episodes"] and r["near_boundary_violation_pct"] is not None]
            if not eligible:
                raise RuntimeError("No complete validation candidate for "+task)
            choices[task] = min(eligible, key=lambda r: abs(r["near_boundary_violation_pct"]-25))
            references[task] = reference
    finally:
        plant.close()
    write_json(OUT/"selected_tasks.json", choices)
    config["selected_tasks"] = choices
    (OUT/"config.locked.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    # Lock on validation data before inspecting independent prediction-test contexts.
    prediction_audit(config)
    return choices


def run_tuning():
    config = yaml.safe_load((OUT/"config.locked.yaml").read_text())
    model, _ = trained("linear", config)
    _, head = trained("control-lifted", config)
    plant = PandaCoordinates(config["systems"]["franka"])
    all_rows, choices = [], {}
    try:
        for task in ("eight", "star"):
            bounds = config["selected_tasks"][task]
            plant.safe_low, plant.safe_high = np.asarray(bounds["safe_low"]), np.asarray(bounds["safe_high"])
            plant.gamma = np.r_[plant.safe_high, -plant.safe_low]
            reference = plant.reference(task, config["prototype"]["evaluation_steps"]+6)[0]
            choices[task] = {}
            for method, parameter, values in (("Tube-KMPC", "tube_quantile", (0.95, 0.975, 0.99, 0.995)),
                                              ("ESO-KMPC", "eso_gain", (0.05, 0.1, 0.2, 0.4))):
                rows = []
                for value in values:
                    controller = controller_factory(method, model, head, plant, config, {parameter: value})
                    metrics = [simulate(controller, plant, reference, seed, bounds["sigma"],
                                        config["panda_prototype"]["validation_steps"])[0]
                               for seed in config["panda_prototype"]["validation_noise_seeds"]]
                    row = dict(task=task, method=method, parameter=parameter, value=value,
                               rmse=metric_mean(metrics, "rmse"),
                               violation_pct=metric_mean(metrics, "violation_pct"),
                               failed_episodes=sum(r["failed"] for r in metrics))
                    rows.append(row); all_rows.append(row)
                    write_json(OUT/"baseline_tuning_candidates.json", all_rows)
                    print("PANDA_BASELINE", task, method, value, row["violation_pct"], flush=True)
                acceptable = [r for r in rows if not r["failed_episodes"] and r["violation_pct"] <= 5]
                best = min(acceptable, key=lambda r: r["rmse"]) if acceptable else min(rows,
                    key=lambda r: (r["failed_episodes"], r["violation_pct"] if r["violation_pct"] is not None else float("inf"),
                                   r["rmse"] if r["rmse"] is not None else float("inf")))
                choices[task][parameter] = best["value"]
        write_json(OUT/"baseline_tuning.json", choices)
    finally:
        plant.close()


def evaluation_case(mode, task, multiplier, config):
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        bounds = config["selected_tasks"][task]
        plant = PandaCoordinates(config["systems"]["franka"], bounds)
        options = json.loads((OUT/"baseline_tuning.json").read_text())[task]
        model, head = trained(mode, config)
        linear, _ = trained("linear", config)
        steps = config["prototype"]["evaluation_steps"]
        reference = plant.reference(task, steps+6)[0]
        path = OUT/"cases"/("%s_%s_%gx.json" % (mode, task, multiplier))
        rows = json.loads(path.read_text()) if path.exists() else []
        rows = [r for r in rows if r.get("termination_policy") == "uniform_first_operating_domain_exit_or_250ms_step_budget"]
        rows = [r for r in rows if r["method"] != "Det-KMPC+Filter"
                or r.get("solver_backend") == "direct_hard7_strict_certificate_restoration_eps1e-8"]
        try:
            for method in METHODS:
                completed = {r["seed"] for r in rows if r["method"] == method}
                if completed == set(config["panda_prototype"]["mc_seeds"]):
                    print("PANDA_REUSE", mode, task, multiplier, method, flush=True)
                    continue
                chosen = linear if method in ("DKUC", "Tube-KMPC", "ESO-KMPC") else model
                controller = controller_factory(method, chosen, head, plant, config, options)
                for seed in config["panda_prototype"]["mc_seeds"]:
                    if seed in completed:
                        continue
                    row, arrays = simulate(controller, plant, reference, seed, bounds["sigma"]*multiplier, steps)
                    row.update(mode=mode, task=task, method=method, noise_multiplier=multiplier)
                    rows.append(row)
                    path = OUT/"cases"/("%s_%s_%gx.json" % (mode, task, multiplier))
                    write_json(path, rows)
                    print("PANDA_SEED", mode, task, multiplier, method, seed,
                          row["completed_steps"], row["failure"], flush=True)
                    if seed == config["panda_prototype"]["mc_seeds"][0]:
                        path = OUT/"traces"/mode/task/("%s_%gx.npz" % (method, multiplier))
                        path.parent.mkdir(parents=True, exist_ok=True)
                        np.savez_compressed(path, **arrays)
                print("PANDA_EVALUATE", mode, task, multiplier, method,
                      "failures", sum(r["failed"] for r in rows if r["method"] == method), flush=True)
        finally:
            plant.close()
        return rows


def aggregate(rows):
    grouped = {}
    for r in rows:
        grouped.setdefault((r["mode"], r["task"], r["noise_multiplier"], r["method"]), []).append(r)
    result = []
    fields = ("rmse", "angle_rmse", "velocity_rmse", "interior_rmse", "violation_pct",
              "near_boundary_violation_pct", "max_violation", "outside_training_domain_pct",
              "saturation_pct", "slack_active_pct", "hard_filter_infeasible_pct", "actual_control_ms_mean")
    for key, values in grouped.items():
        row = dict(zip(("mode", "task", "noise_multiplier", "method"), key))
        row.update(seeds=len(values), failed_episodes=sum(r["failed"] for r in values),
                   completed_steps=sum(r["completed_steps"] for r in values))
        for field in fields:
            a = [r[field] for r in values if r[field] is not None]
            row[field+"_mean"] = float(np.mean(a)) if a else None
            row[field+"_std"] = float(np.std(a)) if a else None
        result.append(row)
    return result


def run_evaluate():
    config = yaml.safe_load((OUT/"config.locked.yaml").read_text())
    jobs = [(mode, task, multiplier, config) for mode in config["panda_prototype"]["modes"]
            for task in ("eight", "star") for multiplier in (1, 3)]
    rows = []
    with ProcessPoolExecutor(max_workers=config["panda_prototype"]["simulation_workers"]) as pool:
        for results in pool.map(evaluation_case, *zip(*jobs)):
            rows.extend(results)
            write_json(OUT/"control_all_seeds.json", rows)
            write_json(OUT/"control_summary.json", aggregate(rows))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=("data", "train", "validate", "tune", "evaluate"), required=True)
    args = parser.parse_args()
    {"data": run_data, "train": run_train, "validate": run_validation,
     "tune": run_tuning, "evaluate": run_evaluate}[args.stage]()


if __name__ == "__main__":
    main()
