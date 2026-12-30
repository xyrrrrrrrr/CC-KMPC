"""Independent Duffing encoders at each h; no nested-coordinate substitution."""

import os
for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[variable] = "1"
from concurrent.futures import ProcessPoolExecutor
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
import yaml
from envs import ScalarPlant, make_dataset, bounded_noise
from models import NumpyModel
from training import train_mean, write_json

ROOT = Path(__file__).resolve().parent
OUT = ROOT/"results/duffing_independent_dimensions"


def one_model(h, seed, config):
    torch.set_num_threads(2)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    dataset = {}
    for split in ("train", "validation"):
        with np.load(OUT/"data"/(split+".npz")) as a:
            dataset[split] = dict(a)
    folder = OUT/"models"/("h%d" % h)/str(seed)
    model = train_mean(folder, 2, 1, h, "control-lifted", seed,
                       dataset["train"], dataset["validation"], config)
    nm = NumpyModel(model)
    xtrain = dataset["train"]["states"][:, :-1][dataset["train"]["valid"]]
    scale = nm.lift(xtrain)[:, 2:].std(0).clip(1e-8)
    points = np.array([[0, 0], [0.25, -0.3], [0.6, 0.5], [-0.8, 0.2]])
    rows = []
    rng = np.random.default_rng(2026120508)
    for point, x in enumerate(points):
        jac = nm.jacobian(x)
        for sigma in (0.0025, 0.005, 0.01, 0.02, 0.04):
            noise = bounded_noise(rng, (4096, 2), sigma)
            delta = nm.lift(x+noise)-nm.lift(x)
            tangent_remainder = delta[:, 2:]-noise@jac.T
            actual = float(np.mean(np.sum(delta**2, axis=-1)))
            rows.append(dict(h=h, seed=seed, point=point, sigma=sigma,
                 independent_training=True, training_trajectories=200, training_steps=200,
                 lifted_second_moment=actual, tangent_prediction=float(sigma**2*(2+np.sum(jac**2))),
                 jacobian_energy=float(np.sum(jac**2)), amplification=actual/(2*sigma**2),
                 tangent_remainder_second_moment=float(np.mean(np.sum(tangent_remainder**2, axis=-1))),
                 unit_variance_coordinate_amplification=float((np.mean(np.sum(noise**2, axis=-1))
                      + np.mean(np.sum((delta[:, 2:]/scale)**2, axis=-1)))/(2*sigma**2)),
                 checkpoint_sha256=hashlib.sha256((folder/"mean.pt").read_bytes()).hexdigest()))
    write_json(folder/"curvature.json", rows)
    print("DIMENSION_MODEL_COMPLETE", h, seed, flush=True)
    return rows


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    config = yaml.safe_load((ROOT/"configs/phase3_scalar_locked.yaml").read_text())
    config["runtime"]["training_num_threads"] = 2
    config["dimension_audit"] = dict(h=[6, 12, 22, 42], model_seeds=[11, 23, 37],
                                    mode="control-lifted", independent_retraining=True,
                                    same_splits_and_hyperparameters=True)
    (OUT/"config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    plant = ScalarPlant("duffing", config["systems"]["duffing"])
    (OUT/"data").mkdir(exist_ok=True)
    for split, count in plant.config["trajectories"].items():
        path = OUT/"data"/(split+".npz")
        if not path.exists():
            data = make_dataset(plant, count, plant.config["trajectory_steps"],
                                plant.config["train_sigma"], config["training"]["split_seeds"][split]+500)
            np.savez_compressed(path, **data)
    jobs = [(h, seed, config) for h in (6, 12, 22, 42) for seed in (11, 23, 37)]
    records = []
    with ProcessPoolExecutor(max_workers=2) as pool:
        for rows in pool.map(one_model, *zip(*jobs)):
            records.extend(rows)
            write_json(OUT/"curvature_all.json", records)
    with (OUT/"curvature_all.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, list(records[0]));writer.writeheader();writer.writerows(records)
    write_json(OUT/"completed.json", dict(models=12, dimensions=[6, 12, 22, 42], seeds=[11, 23, 37],
               full_200_epoch_budget_each=True, phase3_mc_started=False,
               interpretation="Independent learned coordinate scales differ. Raw amplification need not be monotone; unit-variance coordinate values are separately labeled diagnostics."))


if __name__ == "__main__":
    main()
