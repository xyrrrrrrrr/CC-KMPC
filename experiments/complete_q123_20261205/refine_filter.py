"""Audit the hard one-step baseline with explicitly recorded infeasible steps."""

import os
for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[variable] = "1"

from concurrent.futures import ProcessPoolExecutor
import json
import numpy as np
import torch
import yaml
from threadpoolctl import threadpool_limits
from run_phase2 import (ROOT, OUTPUT, ScalarPlant, NumpyModel, NumpyCovariance,
                        load_mean, load_head, make_controller, simulate, aggregate)
from training import write_json


def evaluate_filter(system, mode, config):
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        plant = ScalarPlant(system, config["systems"][system])
        folder = OUTPUT/"models"/system/mode/str(config["prototype"]["control_model_seed"])
        mean = load_mean(folder/"mean.pt")
        model = NumpyModel(mean)
        head = NumpyCovariance(load_head(folder, mean, "JacBlock", config))
        controller = make_controller("Det-KMPC+Filter", model, head, plant, config)
        steps = config["prototype"]["evaluation_steps"]
        reference = plant.reference(steps+controller.H+1)
        rows = []
        for multiplier in config["evaluation"]["noise_multipliers"]:
            for seed in config["evaluation"]["prototype_mc_seeds"]:
                row, arrays = simulate(controller, plant, seed,
                                       plant.config["train_sigma"]*multiplier, steps, reference)
                row.update(system=system, mode=mode, method="Det-KMPC+Filter",
                           noise_multiplier=multiplier)
                rows.append(row)
                if seed == config["evaluation"]["prototype_mc_seeds"][0]:
                    path = OUTPUT/"traces"/system/mode/("Det-KMPC+Filter_%gx.npz" % multiplier)
                    np.savez_compressed(path, **arrays)
            print("HARD_FILTER", system, mode, multiplier,
                  "failed", sum(r["failed"] for r in rows if r["noise_multiplier"] == multiplier),
                  "restored_steps", sum(r["hard_filter_infeasible_steps"] for r in rows
                                        if r["noise_multiplier"] == multiplier), flush=True)
        return rows


def main():
    config = yaml.safe_load((ROOT/"configs/initial.yaml").read_text())
    selected = json.loads((OUTPUT/"selected_task.json").read_text())
    config["systems"]["pendulum"].update(reference_angle_amplitude=selected["amplitude"],
                                         input_limits=[selected["torque"]], horizon=selected["horizon"])
    (OUTPUT/"evaluation_config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    records = json.loads((OUTPUT/"control_all_seeds.json").read_text())
    archive = OUTPUT/"numerical_revision2"
    archive.mkdir(exist_ok=True)
    if not (archive/"soft_filter_all_seeds.json").exists():
        write_json(archive/"soft_filter_all_seeds.json",
                   [r for r in records if r["method"] == "Det-KMPC+Filter"])
    cases = [(system, mode, config) for system in ("duffing", "pendulum")
             for mode in ("bilinear", "control-lifted")]
    with ProcessPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(evaluate_filter, *zip(*cases)))
    replacements = {(r["system"], r["mode"], r["noise_multiplier"], r["seed"]): r
                    for rows in results for r in rows}
    for i, row in enumerate(records):
        if row["method"] == "Det-KMPC+Filter":
            records[i] = replacements[(row["system"], row["mode"], row["noise_multiplier"], row["seed"])]
        else:
            row.setdefault("hard_filter_infeasible_steps", 0)
            row.setdefault("hard_filter_infeasible_pct", 0.0)
    write_json(OUTPUT/"control_all_seeds.json", records)
    write_json(OUTPUT/"control_summary.json", aggregate(records))
    for system, mode, _ in cases:
        write_json(OUTPUT/("control_"+system+"_"+mode+".json"),
                   [r for r in records if r["system"] == system and r["mode"] == mode])
    write_json(OUTPUT/"hard_filter_audit.json",
               dict(episodes=len(replacements), failed_episodes=sum(r["failed"] for r in replacements.values()),
                    restored_steps=sum(r["hard_filter_infeasible_steps"] for r in replacements.values()),
                    primary="hard QP", infeasible_policy="explicitly logged soft feasibility restoration",
                    training_and_other_methods_unchanged=True))


if __name__ == "__main__":
    main()
