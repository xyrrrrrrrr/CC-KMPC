"""Equal-budget, validation-only calibration of tube and ESO baseline settings."""

import json
from pathlib import Path
import numpy as np
import yaml
import torch

from run_phase2 import ROOT, OUTPUT, make_controller, simulate
from envs import ScalarPlant
from models import NumpyModel, NumpyCovariance
from training import load_mean, load_head, write_json


def main():
    torch.set_num_threads(1)
    config = yaml.safe_load((ROOT/"configs/initial.yaml").read_text())
    selected = json.loads((OUTPUT/"selected_task.json").read_text())
    config["systems"]["pendulum"].update(reference_angle_amplitude=selected["amplitude"],
                                         input_limits=[selected["torque"]], horizon=selected["horizon"])
    rows, choices = [], {}
    for system in ("duffing", "pendulum"):
        plant = ScalarPlant(system, config["systems"][system])
        folder = OUTPUT/"models"/system/"control-lifted"/"11"
        mean = load_mean(folder/"mean.pt")
        head = NumpyCovariance(load_head(folder, mean, "JacBlock", config))
        linear = NumpyModel(load_mean(OUTPUT/"models"/system/"linear"/"11"/"mean.pt"))
        H = plant.config.get("horizon", config["controller"]["horizon"])
        reference = plant.reference(401+H)
        choices[system] = {}
        for method, parameter, candidates in (
            ("Tube-KMPC", "tube_quantile", (0.95, 0.975, 0.99, 0.995)),
            ("ESO-KMPC", "eso_gain", (0.05, 0.1, 0.2, 0.4)),
        ):
            candidates_results = []
            for value in candidates:
                controller = make_controller(method, linear, head, plant, config,
                                              baseline_options={parameter: value})
                metrics = [simulate(controller, plant, seed, plant.config["train_sigma"], 400, reference)[0]
                           for seed in range(3001, 3011)]
                values = dict(system=system, method=method, parameter=parameter, value=value,
                              rmse=float(np.mean([r["rmse"] for r in metrics if r["rmse"] is not None])),
                              violation_pct=float(np.mean([r["violation_pct"] for r in metrics
                                                            if r["violation_pct"] is not None])),
                              failures=sum(r["failed"] for r in metrics), seeds=list(range(3001, 3011)))
                candidates_results.append(values)
                rows.append(values)
                write_json(OUTPUT/"baseline_tuning_candidates.json", rows)
            acceptable = [r for r in candidates_results if r["failures"] == 0 and r["violation_pct"] <= 5]
            if acceptable:
                best = min(acceptable, key=lambda r: r["rmse"])
            else:
                best = min(candidates_results, key=lambda r: (r["failures"], r["violation_pct"], r["rmse"]))
            choices[system][parameter] = best["value"]
        write_json(OUTPUT/"baseline_tuning.json", choices)
    print(json.dumps(choices, indent=2))


if __name__ == "__main__":
    main()
