"""Run the paired Panda finite-horizon empirical tube after Phase 4."""

import os
for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[variable] = "1"
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
import time
from time import perf_counter
import numpy as np
import yaml
import torch
import phase2_6_panda as panda
from phase2_6_finalize import summarize
from phase2_5_benchmark import core_load, statistics
from phase4_panels import csv_save

ROOT = panda.ROOT
FORMAL = ROOT / "results/phase3"
OUT = ROOT / "results/panda_finite_horizon_tube"
REPORT = ROOT / "reports/phase4"
METHOD = "Finite-Horizon Tube-KMPC"
QUANTILES = (.95, .975, .99, .995)
CONDITIONS = [(task, noise) for task in ("eight", "star") for noise in (1, 1.5, 2, 3)]


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def nominal_residuals(model, plant):
    with np.load(panda.OUT / "data/validation.npz") as data:
        mask = data["valid"] & np.isclose(data["episode_sigma"], plant.config["train_sigma"])[:, None]
        x, u, y = data["states"][:, :-1][mask], data["controls"][mask], data["states"][:, 1:][mask]
    return y - model.predict(model.lift(x), u)[:, :plant.n]


def margins(model, plant, residuals, quantile, horizon):
    pair = panda.terminal_pair(model, np.diag(plant.config["q_diagonal"]), np.diag(plant.config["r_diagonal"]))
    closed_loop = pair["Ax"] + pair["Bx"] @ pair["Kx"]
    residual_box = np.quantile(abs(residuals), quantile, axis=0)
    power = np.eye(plant.n)
    terms = []
    for _ in range(horizon):
        terms.append(abs(power) @ residual_box)
        power = closed_loop @ power
    return np.cumsum(terms, axis=0) @ abs(plant.Gamma).T


def controller(model, plant, cfg, fixed_margin):
    settings = cfg["controller"]
    return panda.prepare_realtime(panda.KMPC(model, None, plant, settings, deterministic=True,
                                            fixed_margin=fixed_margin), settings)


def validate(cfg):
    candidates = []
    selected = {}
    model, _ = panda.trained("linear", cfg)
    design = cfg["panda_recheck"]
    horizon = cfg["controller"]["horizon"]
    assert horizon == 5 and design["validation_seeds"] == [3201, 3202, 3203]
    for task in ("eight", "star"):
        plant = panda.TaskPanda(cfg["systems"]["franka"], cfg["selected_tasks"][task])
        try:
            reference = plant.reference(task, 1006)[0]
            residuals = nominal_residuals(model, plant)
            assert len(residuals) == 10000
            task_candidates = []
            for quantile in QUANTILES:
                fixed_margin = margins(model, plant, residuals, quantile, horizon)
                c = controller(model, plant, cfg, fixed_margin)
                episodes = [panda.simulate(c, plant, reference, seed, plant.config["train_sigma"],
                                           design["validation_steps"])[0] for seed in design["validation_seeds"]]
                raw_ratio = fixed_margin[:, :plant.n] / ((plant.safe_high - plant.safe_low) / 2)
                task_candidates.append(dict(task=task, quantile=quantile, rmse=panda.metric_mean(episodes, "rmse"),
                    violation_pct=panda.metric_mean(episodes, "violation_pct"), failures=sum(row["failed"] for row in episodes),
                    max_wall_halfwidth_fraction=float(raw_ratio.max()), raw_margin_by_lead_face=fixed_margin.tolist(),
                    episodes=episodes))
            eligible = [row for row in task_candidates if row["failures"] == 0 and row["violation_pct"] <= 5]
            selected[task] = min(eligible, key=lambda row: row["rmse"]) if eligible else min(
                task_candidates, key=lambda row: (row["failures"], row["violation_pct"], row["rmse"]))
            candidates.extend(task_candidates)
        finally:
            plant.close()
    panda.write_json(OUT / "validation_candidates.json", candidates)
    panda.write_json(OUT / "selected.json", selected)
    return selected


def evaluate(task, multiplier, cfg, selection):
    torch.set_num_threads(1)
    bounds = cfg["selected_tasks"][task]
    path = OUT / "cases" / ("%s_%gx.json" % (task, multiplier))
    rows = read(path) if path.exists() else []
    done = {row["seed"] for row in rows}
    plant = panda.TaskPanda(cfg["systems"]["franka"], bounds)
    try:
        model, _ = panda.trained("linear", cfg)
        c = controller(model, plant, cfg, np.array(selection["raw_margin_by_lead_face"]))
        reference = plant.reference(task, 1006)[0]
        for seed in range(2101, 2151):
            if seed in done:
                continue
            row, arrays = panda.simulate(c, plant, reference, seed, bounds["sigma"] * multiplier, 1000)
            row.update(system="franka", mode="control-lifted", task=task, method=METHOD,
                       noise_multiplier=multiplier, tube_quantile=selection["quantile"])
            trace = OUT / "traces" / task / ("%gx_%d.npz" % (multiplier, seed))
            trace.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(trace, states=arrays["states"], controls=arrays["controls"],
                                reference=arrays["reference"][:len(arrays["states"])],
                                noise_seed=seed, noise_sigma=row["sigma"])
            rows.append(row)
            pending = path.with_suffix(".tmp")
            panda.write_json(pending, rows)
            pending.replace(path)
        assert len(rows) == 50 and {row["seed"] for row in rows} == set(range(2101, 2151))
        print(task, multiplier, len(rows), sum(row["failed"] for row in rows), flush=True)
        return rows
    finally:
        plant.close()


def wait_for_export(pid):
    while True:
        try:
            phase3 = read(FORMAL / "progress.json")
        except json.JSONDecodeError:
            time.sleep(1)
            continue
        phase4 = FORMAL / "phase4_progress.json"
        if phase3["status"] == "complete" and phase4.exists() and read(phase4)["status"] == "complete":
            return
        if phase3["status"] == "failed" or not Path(f"/proc/{pid}").exists():
            raise RuntimeError(f"Phase 3/4 completion unavailable: {phase3}")
        time.sleep(30)


def benchmark(cfg, selected):
    allowed = os.sched_getaffinity(0)
    frequency = {}
    for cpu in allowed:
        path = Path(f"/sys/devices/system/cpu/cpu{cpu}/cpufreq/cpuinfo_max_freq")
        frequency[cpu] = int(path.read_text()) if path.exists() else 0
    first = core_load()
    time.sleep(.25)
    last = core_load()
    cores = [cpu for cpu in allowed if frequency[cpu] == max(frequency.values())]
    cpu = max(cores, key=lambda c: (last[c][1] - first[c][1]) / max(last[c][0] - first[c][0], 1))
    result = []
    os.sched_setaffinity(0, {cpu})
    try:
        model, _ = panda.trained("linear", cfg)
        for task, multiplier in CONDITIONS:
            plant = panda.TaskPanda(cfg["systems"]["franka"], cfg["selected_tasks"][task])
            try:
                c = controller(model, plant, cfg, np.array(selected[task]["raw_margin_by_lead_face"]))
                with np.load(OUT / "traces" / task / ("%gx_2101.npz" % multiplier)) as data:
                    states = data["states"]
                reference = plant.reference(task, 1006)[0]
                total, qp = [], []
                for step in range(min(325, len(states) - 1)):
                    start = perf_counter()
                    c.compute(states[step], reference[step:step+6])
                    elapsed = 1000 * (perf_counter() - start)
                    if step >= 25:
                        total.append(elapsed)
                        qp.append(c.info["qp_ms"])
                qp_stats = statistics(qp)
                result.append(dict(task=task, noise_multiplier=multiplier, method=METHOD, cpu=cpu,
                    **statistics(total), qp_mean_ms=qp_stats["mean"], qp_p95_ms=qp_stats["p95"]))
            finally:
                plant.close()
    finally:
        os.sched_setaffinity(0, allowed)
    csv_save(REPORT / "panda_finite_horizon_tube_timing.csv", result)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--wait-for-pid", type=int, default=1938144)
    args = parser.parse_args()
    torch.set_num_threads(1)
    wait_for_export(args.wait_for_pid)
    cfg = yaml.safe_load((FORMAL / "panda_config.yaml").read_text())
    panda.write_json(OUT / "protocol.json", dict(horizon=5, validation_seeds=[3201, 3202, 3203],
        quantiles=QUANTILES, test_seeds=list(range(2101, 2151)), conditions=CONDITIONS,
        calibration="Nominal absolute one-step residual box propagated up to each prediction lead using the frozen closed-loop linear model",
        controller=cfg["controller"]))
    selected_path = OUT / "selected.json"
    selected = read(selected_path) if selected_path.exists() else validate(cfg)
    with ProcessPoolExecutor(max_workers=4) as pool:
        jobs = [pool.submit(evaluate, task, noise, cfg, selected[task]) for task, noise in CONDITIONS]
        rows = [row for job in jobs for row in job.result()]
    assert len(rows) == 400
    summary = summarize(rows)
    csv_save(OUT / "control_all_seeds.csv", rows)
    csv_save(REPORT / "panda_finite_horizon_tube_summary.csv", summary)
    benchmark(cfg, selected)
    panda.write_json(OUT / "completed.json", dict(episodes=len(rows), failures=sum(row["failed"] for row in rows)))
    from phase3_final_report import build_report
    build_report()


if __name__ == "__main__":
    main()
