"""Phase 2 audits for curvature, terminal weights, OOD and task sensitivity."""

from pathlib import Path
import numpy as np
from scipy.linalg import block_diag
from scipy.stats import norm
import torch

from controllers import KMPC, OODEstimator, condense, terminal_pair
from envs import ScalarPlant, bounded_noise
from models import NumpyModel, NumpyCovariance
from training import load_mean, load_head, write_json


def dare_audit(output, system, mode, config):
    plant = ScalarPlant(system, config["systems"][system])
    rows, traces = [], {}
    for seed in config["prototype"]["training_seeds"]:
        folder = output/"models"/system/mode/str(seed)
        model = NumpyModel(load_mean(folder/"mean.pt"))
        for terminal in ("manifold", "full"):
            for horizon in (1, plant.config.get("horizon", config["controller"]["horizon"])):
                row = dict(system=system, mode=mode, seed=seed, terminal=terminal, horizon=horizon)
                try:
                    pair = terminal_pair(model, np.diag(plant.config["q_diagonal"]),
                                          np.diag(plant.config["r_diagonal"]),
                                          full_dimension=terminal == "full")
                    Mz, Mu = condense(model.A, np.broadcast_to(pair["Bstar"], (horizon, model.h, model.m)))
                    Qlift = np.diag(np.r_[plant.config["q_diagonal"], np.zeros(model.h-model.n)])
                    QH = block_diag(*([Qlift]*(horizon-1)+[pair["Pf"]]))
                    RH = np.kron(np.eye(horizon), pair["Rstar"])
                    gain = -np.linalg.solve(Mu.T@QH@Mu+RH, Mu.T@QH@Mz)[:model.m]
                    C = np.eye(model.n, model.h)
                    radius = float(max(abs(np.linalg.eigvals(C@(model.A+pair["Bstar"]@gain)@pair["Jphi"]))))
                    initial = np.array([0.08, -0.05])
                    x, actions = [initial], []
                    zstar = model.lift(np.zeros(2))
                    for _ in range(300):
                        effective = gain@(model.lift(x[-1])-zstar)
                        gating = model.gains(x[-1]) if mode == "control-lifted" else np.ones(1)
                        action = np.clip(effective/gating, -plant.limit, plant.limit)
                        next_x = plant.step(x[-1], action)
                        x.append(next_x)
                        actions.append(action)
                        if np.max(abs(next_x)) > 100 or not np.isfinite(next_x).all():
                            break
                    row.update(success=True, radius=radius,
                               full_lifted_radius=float(max(abs(np.linalg.eigvals(model.A+pair["Bstar"]@gain)))),
                               terminal_condition=float(np.linalg.cond(pair["Pf"])),
                               final_state_norm=float(np.linalg.norm(x[-1])),
                               max_state_norm=float(np.linalg.norm(x, axis=1).max()),
                               simulated_steps=len(actions))
                    # Manifold Pf is deliberately semidefinite; condition is infinite.
                    if not np.isfinite(row["terminal_condition"]):
                        row["terminal_condition"] = None
                    traces["%d_%s_H%d" % (seed, terminal, horizon)] = np.asarray(x)
                except Exception as error:
                    row.update(success=False, failure="%s: %s" % (type(error).__name__, error))
                rows.append(row)
    path = output/"diagnostics"/(system+"_"+mode)
    path.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path/"dare_trajectories.npz", **traces)
    write_json(path/"dare.json", rows)
    return rows


def curvature_audit(output, system, mode, config):
    seed = config["prototype"]["training_seeds"][0]
    model = NumpyModel(load_mean(output/"models"/system/mode/str(seed)/"mean.pt"))
    rng = np.random.default_rng(2026120508)
    points = np.array([[0.0, 0.0], [0.25, -0.3], [0.6, 0.5], [-0.8, 0.2]])
    rows = []
    # Nested coordinates of one fixed learned representation isolate the
    # mathematical dimension contribution without changing trained encoders.
    for point_id, x in enumerate(points):
        for sigma in (0.0025, 0.005, 0.01, 0.02, 0.04):
            noise = bounded_noise(rng, (4096, 2), sigma)
            change = model.lift(x+noise)-model.lift(x)
            for h in (4, 8, 12, model.h):
                local_jac = model.jacobian(x)[:h-2]
                eta = change[:, 2:h] - noise @ local_jac.T
                actual = float(np.mean(np.sum(change[:, :h]**2, axis=1)))
                predicted = float(sigma**2*(2+np.sum(local_jac**2)))
                rows.append(dict(point=point_id, x=x.tolist(), h=h, sigma=sigma,
                                 lifted_second_moment=actual, tangent_prediction=predicted,
                                 amplification=actual/(2*sigma**2),
                                 off_manifold_second_moment=float(np.mean(np.sum(eta**2, axis=1)))))
    write_json(output/"diagnostics"/(system+"_"+mode)/"curvature.json", rows)
    return rows


def validation_task_sweep(output, config, simulate, make_controller):
    """Fix the task using validation seeds, reporting every attempted setting."""
    folder = output/"models"/"pendulum"/"control-lifted"/str(config["prototype"]["training_seeds"][0])
    mean = load_mean(folder/"mean.pt")
    model = NumpyModel(mean)
    head = NumpyCovariance(load_head(folder, mean, "JacBlock", config))
    rows = []
    for amplitude in (0.34, 0.345, 0.35):
        for torque in (5.0, 5.5, 6.0):
            for horizon in (8, 10):
                cfg = dict(config["systems"]["pendulum"])
                cfg.update(reference_angle_amplitude=amplitude, input_limits=[torque], horizon=horizon)
                plant = ScalarPlant("pendulum", cfg)
                reference = plant.reference(400+horizon+1)
                controller = make_controller("Det-KMPC", model, head, plant, config)
                metrics = [simulate(controller, plant, seed, cfg["train_sigma"], 400, reference)[0]
                           for seed in range(3001, 3011)]
                values = [r["near_boundary_violation_pct"] for r in metrics
                          if r["near_boundary_violation_pct"] is not None]
                rows.append(dict(amplitude=amplitude, torque=torque, horizon=horizon,
                                 sigma=cfg["train_sigma"], validation_seeds=list(range(3001, 3011)),
                                 near_boundary_violation_pct=float(np.mean(values)),
                                 rmse=float(np.mean([r["rmse"] for r in metrics if r["rmse"] is not None])),
                                 failed_episodes=sum(r["failed"] for r in metrics)))
                write_json(output/"task_validation.json", rows)
    # Predeclared target is 15--35 percent, not maximization of method advantage.
    eligible = [r for r in rows if not r["failed_episodes"]]
    selected = min(eligible, key=lambda r: abs(r["near_boundary_violation_pct"]-25))
    selected["within_target_band"] = 15 <= selected["near_boundary_violation_pct"] <= 35
    selected["selection_scope"] = "Phase 2 validation-only provisional task; Phase 3 requires user approval"
    write_json(output/"selected_task.json", selected)
    return selected


def sensitivity(output, system, mode, config, simulate, make_controller):
    cfg = config["systems"][system]
    plant = ScalarPlant(system, cfg)
    folder = output/"models"/system/mode/str(config["prototype"]["training_seeds"][0])
    mean = load_mean(folder/"mean.pt")
    model = NumpyModel(mean)
    head = NumpyCovariance(load_head(folder, mean, "JacBlock", config))
    baseline_horizon = cfg.get("horizon", config["controller"]["horizon"])
    settings = [dict(axis="horizon", value=h, horizon=h) for h in (1, 5, 8, 10)]
    settings += [dict(axis="risk", value=risk, risk=risk) for risk in (0.01, 0.05, 0.1)]
    settings += [dict(axis="alpha", value=alpha, alpha=alpha) for alpha in (0.005, 0.02, 0.1)]
    settings += [dict(axis="quantile", value=quantile, quantile=quantile) for quantile in ("gaussian", "cantelli")]
    rows = []
    for item in settings:
        options = {k: v for k, v in item.items() if k not in ("axis", "value")}
        horizon = options.get("horizon", baseline_horizon)
        reference = plant.reference(200+horizon+1)
        controller = make_controller("CC-KMPC", model, head, plant, config, **options)
        metrics = []
        for seed in config["evaluation"]["prototype_mc_seeds"]:
            metric, _ = simulate(controller, plant, seed, cfg["train_sigma"]*2, 200, reference)
            metrics.append(metric)
        row = dict(system=system, mode=mode, axis=item["axis"], value=item["value"],
                   seeds=len(metrics), failed_episodes=sum(r["failed"] for r in metrics))
        for metric in ("rmse", "interior_rmse", "violation_pct", "near_boundary_violation_pct"):
            values = [r[metric] for r in metrics if r[metric] is not None]
            row[metric] = float(np.mean(values)) if values else None
        rows.append(row)
        write_json(output/("sensitivity_"+system+"_"+mode+".json"), rows)
    return rows
