"""Isolated one-core replay of actual nominal and OOD Panda control states."""

import os
for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[variable] = "1"
import json
from pathlib import Path
import subprocess
from time import perf_counter, sleep
import numpy as np
import torch
from threadpoolctl import threadpool_limits, threadpool_info
import yaml
from phase2_5_panda import (ROOT, OUT, METHODS, PandaCoordinates, trained,
                            controller_factory, write_json)


def core_load():
    result = {}
    for line in Path("/proc/stat").read_text().splitlines():
        if line.startswith("cpu") and line[3:4].isdigit():
            fields = line.split();values = list(map(int, fields[1:]))
            result[int(fields[0][3:])] = (sum(values), values[3]+values[4])
    return result


def statistics(values):
    return dict(samples=len(values), mean=float(np.mean(values)) if values else None,
                std=float(np.std(values)) if values else None,
                p95=float(np.quantile(values, 0.95)) if values else None,
                max=float(max(values)) if values else None)


def main():
    assert json.loads((OUT/"progress.json").read_text()).get("completed"), "Finish parallel evaluation first"
    assert (ROOT/"results/duffing_independent_dimensions/completed.json").exists(), "Finish training before timing"
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    allowed = sorted(os.sched_getaffinity(0))
    frequencies = {}
    for cpu in allowed:
        p = Path("/sys/devices/system/cpu/cpu%d/cpufreq/cpuinfo_max_freq" % cpu)
        frequencies[cpu] = int(p.read_text()) if p.exists() else 0
    fast = [cpu for cpu in allowed if frequencies[cpu] == max(frequencies.values())]
    first = core_load();sleep(0.25);second = core_load()
    busy = {cpu:1-(second[cpu][1]-first[cpu][1])/max(second[cpu][0]-first[cpu][0], 1) for cpu in fast}
    chosen = min(fast, key=lambda cpu: (busy[cpu], cpu == 0, cpu))
    os.sched_setaffinity(0, {chosen})
    config = yaml.safe_load((OUT/"config.locked.yaml").read_text())
    options = json.loads((OUT/"baseline_tuning.json").read_text())
    metadata = dict(cpu=subprocess.run(["lscpu"],capture_output=True,text=True).stdout,
                    affinity=[chosen], max_frequency_khz=frequencies[chosen], pre_benchmark_core_busy=busy,
                    load_average=os.getloadavg(), threadpools=threadpool_info(),
                    scope="same-controller replay of saved seed1001 states at 1x and 3x; 25 warmups; up to 300 measured steps; plant, reference, logging and IO excluded",
                    replay_discontinuity=False, training_and_parallel_evaluation_complete=True)
    rows = []
    with threadpool_limits(limits=1):
        for mode in ("control-lifted", "bilinear"):
            model, head = trained(mode, config)
            linear, _ = trained("linear", config)
            for task in ("eight", "star"):
                plant = PandaCoordinates(config["systems"]["franka"], config["selected_tasks"][task])
                try:
                    for multiplier in (1, 3):
                        for method in METHODS:
                            chosen_model = linear if method in ("DKUC", "Tube-KMPC", "ESO-KMPC") else model
                            controller = controller_factory(method, chosen_model, head, plant, config, options[task])
                            with np.load(OUT/"traces"/mode/task/("%s_%gx.npz" % (method, multiplier))) as source:
                                states, reference, actions = source["states"], source["reference"], source["controls"]
                            horizon = controller.H
                            count = min(len(actions), len(reference)-horizon, 325)
                            complete, qp, gaps = [], [], []
                            restorations, retries = 0, 0
                            failure = None
                            for k in range(max(count, 0)):
                                try:
                                    start = perf_counter()
                                    action = controller.compute(states[k], reference[k:k+horizon+1])
                                    elapsed = 1000*(perf_counter()-start)
                                except Exception as error:
                                    failure = "%s: %s" % (type(error).__name__, error)
                                    break
                                if k >= 25:
                                    complete.append(elapsed);qp.append(controller.info["qp_ms"])
                                    gaps.append(float(np.max(np.abs((action-actions[k])*plant.scale))))
                                    restorations += int(controller.info.get("hard_filter_infeasible", False))
                                    retries += controller.info.get("retries", 0)
                            row = dict(mode=mode, task=task, noise_multiplier=multiplier, method=method,
                                       complete_step_ms=statistics(complete), qp_update_solve_ms=statistics(qp),
                                       replay_max_physical_torque_gap_nm=max(gaps) if gaps else None,
                                       hard_filter_infeasible_steps=restorations, qp_retries=retries,
                                       failure=failure, solver_setup_count=controller.qp.setup_count)
                            rows.append(row)
                            write_json(OUT/"timing_all_methods.json", dict(metadata=metadata, rows=rows))
                            print("TIMING", mode, task, multiplier, method, row["complete_step_ms"], failure, flush=True)
                finally:
                    plant.close()


if __name__ == "__main__":
    main()
