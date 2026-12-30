"""Common in-domain observation workload for a fair two-mode latency comparison."""

import os
for key in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"):
    os.environ[key] = "1"
import hashlib
import json
from time import perf_counter
import numpy as np
import torch
from threadpoolctl import threadpool_limits, threadpool_info
import yaml
from phase2_5_panda import OUT, trained, PandaCoordinates, controller_factory, write_json
from phase2_5_benchmark import statistics
from envs import bounded_noise


def main():
    torch.set_num_threads(1)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    earlier = json.loads((OUT/"timing_all_methods.json").read_text())
    os.sched_setaffinity(0, set(earlier["metadata"]["affinity"]))
    config = yaml.safe_load((OUT/"config.locked.yaml").read_text())
    rows = []
    with threadpool_limits(limits=1):
        for task in ("eight", "star"):
            plant = PandaCoordinates(config["systems"]["franka"], config["selected_tasks"][task])
            reference = plant.reference(task, 331)[0]
            try:
                for multiplier in (1,3):
                    noise = bounded_noise(np.random.default_rng(1001),(325,14),
                                          config["systems"]["franka"]["train_sigma"]*multiplier)
                    observations = reference[:325]+noise
                    digest = hashlib.sha256(observations.tobytes()).hexdigest()
                    for mode in ("control-lifted","bilinear"):
                        model, head = trained(mode,config)
                        controller = controller_factory("CC-KMPC",model,head,plant,config)
                        complete, qp, iterations = [],[],[]
                        failure = None
                        for k in range(325):
                            try:
                                start = perf_counter()
                                controller.compute(observations[k],reference[k:k+6])
                                elapsed = 1000*(perf_counter()-start)
                            except Exception as error:
                                failure = "%s: %s" % (type(error).__name__,error)
                                break
                            if k>=25:
                                complete.append(elapsed);qp.append(controller.info["qp_ms"])
                                iterations.append(controller.info["iterations"])
                        row=dict(mode=mode,task=task,noise_multiplier=multiplier,
                                 complete_step_ms=statistics(complete),qp_update_solve_ms=statistics(qp),
                                 mean_iterations=float(np.mean(iterations)) if iterations else None,
                                 observations_sha256=digest,failure=failure)
                        rows.append(row)
                        write_json(OUT/"timing_common_observations.json",dict(metadata=dict(
                            scope="common reference-neighborhood observations; x=reference+bounded noise; not a closed-loop safety evaluation",
                            timing_scope="complete compute call including encoding, causal OOD, tightening, QP and recovery; observation generation and IO excluded",
                            all_modes_same_observations=True,cpu_affinity=sorted(os.sched_getaffinity(0)),
                            threadpools=threadpool_info(),load_average=os.getloadavg()),rows=rows))
                        print("COMMON_TIMING",mode,task,multiplier,row["complete_step_ms"],flush=True)
            finally:
                plant.close()


if __name__=="__main__":
    main()
