"""Run only the authorized prototype stages, with durable process status."""

import json
import os
from pathlib import Path
import subprocess
import sys
from datetime import datetime, timezone


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT/"results"/"phase2_v2"
OUTPUT.mkdir(parents=True, exist_ok=True)
environment = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
progress = dict(scope="Phase 2 only; Phase 3 awaits user review", stages=[])
stages = [
    ("tests", [sys.executable, "-m", "pytest", "tests/test_math_invariants.py", "-v", "-s",
               "--junitxml=results/phase1/junit.xml"]),
    ("train", [sys.executable, "-u", str(ROOT/"run_phase2.py"), "--stage", "train"]),
    ("calibrate", [sys.executable, "-u", str(ROOT/"run_phase2.py"), "--stage", "calibrate"]),
    ("tune_baselines", [sys.executable, "-u", str(ROOT/"tune_baselines.py")]),
    ("diagnostics", [sys.executable, "-u", str(ROOT/"run_phase2.py"), "--stage", "diagnostics"]),
    ("evaluate", [sys.executable, "-u", str(ROOT/"run_phase2.py"), "--stage", "evaluate"]),
    ("sensitivity", [sys.executable, "-u", str(ROOT/"run_phase2.py"), "--stage", "sensitivity"]),
    ("ood_monitor", [sys.executable, "-u", str(ROOT/"ood_monitor.py")]),
    ("timing", [sys.executable, "-u", str(ROOT/"benchmark_all.py")]),
    ("export", [sys.executable, "-u", str(ROOT/"export_phase2.py")]),
]
(ROOT/"results/phase1").mkdir(parents=True, exist_ok=True)
for stage, command in stages:
    record = dict(stage=stage, started_utc=datetime.now(timezone.utc).isoformat())
    progress["stages"].append(record)
    (OUTPUT/"progress.json").write_text(json.dumps(progress, indent=2))
    log_path = ROOT/"results/phase1/tests.log" if stage == "tests" else OUTPUT/(stage+".log")
    with log_path.open("a") as log:
        result = subprocess.run(command,
                                cwd=ROOT, env=environment, stdout=log, stderr=subprocess.STDOUT)
    record["completed_utc"] = datetime.now(timezone.utc).isoformat()
    record["returncode"] = result.returncode
    (OUTPUT/"progress.json").write_text(json.dumps(progress, indent=2))
    if result.returncode:
        raise SystemExit(result.returncode)
progress["completed"] = True
(OUTPUT/"progress.json").write_text(json.dumps(progress, indent=2))
