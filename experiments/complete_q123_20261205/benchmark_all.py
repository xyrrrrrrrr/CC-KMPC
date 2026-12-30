"""Dedicated sequential one-thread timing after prototype computations finish."""

import os
for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[variable] = "1"

import json
import yaml
import torch
from threadpoolctl import threadpool_limits
from run_phase2 import ROOT, OUTPUT, timing_benchmark
from training import write_json


torch.set_num_threads(1)
allowed = sorted(os.sched_getaffinity(0))
frequency = {}
for cpu in allowed:
    path = ROOT / ("/sys/devices/system/cpu/cpu%d/cpufreq/cpuinfo_max_freq" % cpu)
    frequency[cpu] = int(path.read_text()) if path.exists() else 0
fastest = max(frequency.values())
performance_cores = [cpu for cpu in allowed if frequency[cpu] == fastest]
chosen_cpu = performance_cores[min(2, len(performance_cores)-1)]
os.sched_setaffinity(0, {chosen_cpu})
config = yaml.safe_load((ROOT/"configs/initial.yaml").read_text())
selected = json.loads((OUTPUT/"selected_task.json").read_text())
config["systems"]["pendulum"].update(reference_angle_amplitude=selected["amplitude"],
                                     input_limits=[selected["torque"]], horizon=selected["horizon"])
rows = []
with threadpool_limits(limits=1):
    for system in ("duffing", "pendulum"):
        for mode in ("bilinear", "control-lifted"):
            for method in ("CC-KMPC", "CC-KMPC-without-OOD", "Det-KMPC",
                           "Det-KMPC+Filter", "DKUC", "Tube-KMPC", "ESO-KMPC"):
                rows.append(timing_benchmark(system, mode, config, method))
                rows[-1]["cpu_affinity"] = sorted(os.sched_getaffinity(0))
                rows[-1]["cpu_max_frequency_khz"] = frequency[chosen_cpu]
                print("TIMING", system, mode, method, rows[-1]["complete_step_ms"], flush=True)
                write_json(OUTPUT/"timing_all_methods.json", rows)
