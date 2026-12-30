"""Ten-seed OOD covariance tracking, retaining only compact time-series summaries."""

import json
import numpy as np
import yaml
import torch
from envs import ScalarPlant
from models import NumpyModel, NumpyCovariance
from training import load_mean, load_head, write_json
from run_phase2 import ROOT, OUTPUT, simulate, make_controller


torch.set_num_threads(1)
config = yaml.safe_load((ROOT/"configs/initial.yaml").read_text())
selected = json.loads((OUTPUT/"selected_task.json").read_text())
config["systems"]["pendulum"].update(reference_angle_amplitude=selected["amplitude"],
                                     input_limits=[selected["torque"]], horizon=selected["horizon"])
summary, arrays = [], {}
for system in ("duffing", "pendulum"):
    folder = OUTPUT/"models"/system/"control-lifted"/"11"
    mean = load_mean(folder/"mean.pt")
    model = NumpyModel(mean)
    head = NumpyCovariance(load_head(folder, mean, "JacBlock", config))
    plant = ScalarPlant(system, config["systems"][system])
    steps = config["prototype"]["evaluation_steps"]
    H = plant.config.get("horizon", config["controller"]["horizon"])
    reference = plant.reference(steps+H+1)
    for multiplier in (1.0, 3.0):
        estimates, metrics = [], []
        for seed in config["evaluation"]["prototype_mc_seeds"]:
            controller = make_controller("CC-KMPC", model, head, plant, config)
            metric, trace = simulate(controller, plant, seed, plant.config["train_sigma"]*multiplier,
                                     steps, reference)
            assert not metric["failed"], metric["failure"]
            estimates.append(np.trace(trace["shift"], axis1=-2, axis2=-1)/2)
            metrics.append(metric)
        estimates = np.stack(estimates)
        true_delta = (multiplier**2-1)*plant.config["train_sigma"]**2
        arrays["%s_%gx" % (system, multiplier)] = estimates
        summary.append(dict(system=system, noise_multiplier=multiplier, seeds=10,
                            true_delta_variance=true_delta,
                            mean_last100_estimated_variance=float(estimates[:, -100:].mean()),
                            mean_last100_abs_error=float(np.abs(estimates[:, -100:]-true_delta).mean()),
                            mean_rmse=float(np.mean([r["rmse"] for r in metrics]))))
np.savez_compressed(OUTPUT/"ood_covariance_monitor.npz", **arrays)
write_json(OUTPUT/"ood_covariance_monitor.json", summary)
print(json.dumps(summary, indent=2))
