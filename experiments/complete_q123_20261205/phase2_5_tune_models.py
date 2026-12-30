"""Equal-budget validation-only Panda mean-model conditioning diagnostic."""

import os
for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[variable] = "1"
from concurrent.futures import ProcessPoolExecutor
import copy
import json
from pathlib import Path
import shutil
import numpy as np
import torch
from scipy.linalg import block_diag
import yaml
from phase2_5_panda import ROOT, OUT, PandaCoordinates, load_data
from models import NumpyModel
from controllers import terminal_pair, condense
from training import train_mean, train_head, load_mean, write_json


def validation_rmse(model, dataset):
    examples = [(ep, k) for ep in range(len(dataset["valid"]))
                for k in range(0, 241, 10) if dataset["valid"][ep, k:k+10].all()]
    examples = [examples[i] for i in np.linspace(0, len(examples)-1, 256, dtype=int)]
    x = np.stack([dataset["states"][ep, k] for ep, k in examples])
    controls = np.stack([dataset["controls"][ep, k:k+10] for ep, k in examples])
    truth = np.stack([dataset["states"][ep, k+1:k+11] for ep, k in examples])
    nm = NumpyModel(model)
    z, errors = nm.lift(x), []
    for k in range(10):
        z = nm.predict(z, controls[:, k])
        errors.append((z[:, :14]-truth[:, k])**2)
    return float(np.sqrt(np.mean(errors)))


def candidate(mode, penalty, learning_rate, config, actual_A, actual_B):
    torch.set_num_threads(4)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    label = "lambda_%g_lr_%g" % (penalty, learning_rate)
    folder = OUT/"model_candidates"/mode/label
    folder.mkdir(parents=True, exist_ok=True)
    cfg = copy.deepcopy(config)
    cfg["training"]["lambda_l2"] = penalty
    cfg["training"]["learning_rates"][0] = learning_rate
    (folder/"config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    if penalty == 1e-5 and learning_rate == 1e-3 and not (folder/"mean.pt").exists():
        for filename in ("mean.pt", "mean_summary.json", "mean_epochs.json"):
            shutil.copyfile(OUT/"models_initial"/mode/"11"/filename, folder/filename)
    dataset = load_data()
    model = train_mean(folder, 14, 7, 46, mode, 11, dataset["train"], dataset["validation"], cfg)
    nm = NumpyModel(model)
    plant = PandaCoordinates(cfg["systems"]["franka"])
    try:
        pair = terminal_pair(nm, np.diag(plant.config["q_diagonal"]), np.diag(plant.config["r_diagonal"]))
        Mz, Mu = condense(nm.A, np.broadcast_to(pair["Bstar"], (5, 46, 7)))
        Q = block_diag(*([np.diag(np.r_[plant.config["q_diagonal"], np.zeros(32)])]*4+[pair["Pf"]]))
        RH = np.kron(np.eye(5), pair["Rstar"])
        gate = nm.gains(np.zeros(14)) if mode == "control-lifted" else np.ones(7)
        K = -np.linalg.solve(Mu.T@Q@Mu+RH, Mu.T@Q@Mz)[:7]@pair["Jphi"]/gate[:, None]
        radius = float(max(abs(np.linalg.eigvals(actual_A+actual_B@K))))
        row = dict(mode=mode, lambda_l2=penalty, learning_rate=learning_rate,
                   validation_multistep_rmse=validation_rmse(model, dataset["validation"]),
                   actual_local_H5_radius=radius, learned_local_radius=pair["radius"],
                   state_jacobian_error=float(np.linalg.norm(pair["Ax"]-actual_A)),
                   folder=str(folder.relative_to(OUT)))
    finally:
        plant.close()
    write_json(folder/"selection_metrics.json", row)
    print("MODEL_CANDIDATE", mode, penalty, learning_rate, row["validation_multistep_rmse"], radius, flush=True)
    return row


def final_head(mode, folder, config):
    torch.set_num_threads(4)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    data = load_data()
    folder = OUT/folder
    mean = load_mean(folder/"mean.pt")
    if mode != "linear":
        torch.manual_seed(11)
        train_head(folder, mean, data["train"], data["validation"], config, "JacBlock")
    target = OUT/"models"/mode/"11"
    target.mkdir(parents=True, exist_ok=True)
    for filename in ("mean.pt", "mean_summary.json", "mean_epochs.json", "JacBlock.pt", "JacBlock_summary.json", "JacBlock_epochs.json", "config.yaml", "selection_metrics.json"):
        if (folder/filename).exists():
            shutil.copyfile(folder/filename, target/filename)


def main():
    config = yaml.safe_load((OUT/"config.data_training.yaml").read_text())
    if not (OUT/"models_initial").exists():
        (OUT/"models").rename(OUT/"models_initial")
    design = dict(candidates=[dict(lambda_l2=p, learning_rate=lr) for p in (1e-5, 1e-7) for lr in (1e-3, 1e-4)],
                  budget="four full 200-epoch candidates per mode; initial candidate reused",
                  model_seed=11, stage1_objective_unchanged=True, shared_data=True,
                  selection="minimum held-out validation 1..10 step RMSE among actual local H5 radius < 0.99; otherwise minimum validation RMSE with unhealthy flag",
                  rationale="Small offline prediction error did not certify physical closed-loop input/state Jacobians",
                  test_noise_seeds_used=False)
    write_json(OUT/"model_tuning_design.json", design)
    plant = PandaCoordinates(config["systems"]["franka"])
    eps, x, u = 1e-5, np.zeros(14), np.zeros(7)
    A = np.stack([(plant.step(x+eps*np.eye(14)[i], u)-plant.step(x-eps*np.eye(14)[i], u))/(2*eps) for i in range(14)], axis=-1)
    B = np.stack([(plant.step(x, u+eps*np.eye(7)[i])-plant.step(x, u-eps*np.eye(7)[i]))/(2*eps) for i in range(7)], axis=-1)
    plant.close()
    jobs = [(mode, p, lr, config, A, B) for mode in ("control-lifted", "bilinear", "linear")
            for p in (1e-5, 1e-7) for lr in (1e-3, 1e-4)]
    rows = []
    with ProcessPoolExecutor(max_workers=2) as pool:
        for row in pool.map(candidate, *zip(*jobs)):
            rows.append(row); write_json(OUT/"model_tuning_candidates.json", rows)
    choices = {}
    for mode in ("control-lifted", "bilinear", "linear"):
        candidates = [r for r in rows if r["mode"] == mode]
        eligible = [r for r in candidates if r["actual_local_H5_radius"] < 0.99]
        best = min(eligible or candidates, key=lambda r: r["validation_multistep_rmse"])
        choices[mode] = dict(best, local_stability_check_passed=bool(eligible))
    write_json(OUT/"model_tuning_selected.json", choices)
    jobs = [(mode, row["folder"], config) for mode, row in choices.items()]
    with ProcessPoolExecutor(max_workers=2) as pool:
        list(pool.map(final_head, *zip(*jobs)))
    write_json(OUT/"model_tuning_complete.json", dict(modes=list(choices),
               candidates_per_mode=4, selected_heads_seed=11, completed=True))


if __name__ == "__main__":
    main()
