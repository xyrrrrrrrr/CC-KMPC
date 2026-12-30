"""Re-run the final controller revision, then export the Phase 2 review bundle."""

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import yaml


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT/"results/phase2_v2"
environment = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
config = yaml.safe_load((ROOT/"configs/initial.yaml").read_text())
selected = json.loads((OUTPUT/"selected_task.json").read_text())
config["systems"]["pendulum"].update(reference_angle_amplitude=selected["amplitude"],
                                     input_limits=[selected["torque"]], horizon=selected["horizon"])
(OUTPUT/"evaluation_config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
progress = dict(revision="physical_qp_equivalent_scaling_persistent_rho",
                scope="Phase 1 and Phase 2 only; Phase 3 awaits user review", stages=[])
commands = [
    ("tests", [sys.executable, "-m", "pytest", "tests/test_math_invariants.py", "-v", "-s",
               "--junitxml=results/phase1/junit.xml"]),
    ("evaluate", [sys.executable, "-u", "run_phase2.py", "--stage", "evaluate"]),
    ("sensitivity", [sys.executable, "-u", "run_phase2.py", "--stage", "sensitivity"]),
    ("ood_monitor", [sys.executable, "-u", "ood_monitor.py"]),
    ("timing", [sys.executable, "-u", "benchmark_all.py"]),
    ("export", [sys.executable, "-u", "export_phase2.py"]),
]
for name, command in commands:
    row = dict(stage=name, started_utc=datetime.now(timezone.utc).isoformat())
    progress["stages"].append(row)
    (OUTPUT/"final_progress.json").write_text(json.dumps(progress, indent=2))
    log_path = ROOT/"results/phase1/tests.log" if name == "tests" else OUTPUT/(name+"_final.log")
    with log_path.open("w") as log:
        result = subprocess.run(command, cwd=ROOT, env=environment,
                                stdout=log, stderr=subprocess.STDOUT)
    row.update(returncode=result.returncode, completed_utc=datetime.now(timezone.utc).isoformat())
    (OUTPUT/"final_progress.json").write_text(json.dumps(progress, indent=2))
    if result.returncode:
        raise SystemExit(result.returncode)
progress["completed"] = True
(OUTPUT/"final_progress.json").write_text(json.dumps(progress, indent=2))
