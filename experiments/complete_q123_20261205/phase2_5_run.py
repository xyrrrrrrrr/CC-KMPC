"""Panda prototype orchestration; no automatic full experiment without health gate."""

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
OUT = ROOT/"results/phase2_5_panda"
OUT.mkdir(parents=True, exist_ok=True)
status = dict(scope="Phase 2.5 only; dedicated timing and health review follow", stages=[])
environment = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
for stage in ("train", "validate", "tune", "evaluate"):
    row = dict(stage=stage, started_utc=datetime.now(timezone.utc).isoformat())
    status["stages"].append(row)
    (OUT/"progress.json").write_text(json.dumps(status, indent=2))
    with (OUT/(stage+".log")).open("w") as log:
        result = subprocess.run([sys.executable, "-u", "phase2_5_panda.py", "--stage", stage],
                                cwd=ROOT, env=environment, stdout=log, stderr=subprocess.STDOUT)
    row.update(returncode=result.returncode, completed_utc=datetime.now(timezone.utc).isoformat())
    (OUT/"progress.json").write_text(json.dumps(status, indent=2))
    if result.returncode:
        raise SystemExit(result.returncode)
status["completed"] = True
(OUT/"progress.json").write_text(json.dumps(status, indent=2))
