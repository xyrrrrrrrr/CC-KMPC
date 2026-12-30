"""Complete the ten-seed prototype, then perform isolated timing and reporting."""

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
OUT = ROOT/"results/phase2_5_panda"
environment = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
status = dict(scope="Final Phase 2.5 numerical revision; Phase 3 conditional on health", stages=[])
commands = [
    ("tests", [sys.executable,"-m","pytest","tests/test_math_invariants.py","tests/test_panda_coordinates.py","tests/test_panda_qp_units.py","-v","-s","--junitxml=results/phase2_5_panda/junit.xml"]),
    ("scalar_diagnostics", [sys.executable,"-u","phase2_5_scalar_diagnostics.py"]),
    ("evaluate", [sys.executable,"-u","phase2_5_panda.py","--stage","evaluate"]),
    ("timing", [sys.executable,"-u","phase2_5_benchmark.py"]),
    ("report", [sys.executable,"-u","phase2_5_report.py"]),
    ("figures", [sys.executable,"-u","figures/gen_fig_phase2_5.py"]),
]
for name, command in commands:
    row = dict(stage=name, started_utc=datetime.now(timezone.utc).isoformat())
    status["stages"].append(row)
    (OUT/"final_progress.json").write_text(json.dumps(status,indent=2))
    with (OUT/(name+".final.log")).open("w") as log:
        result = subprocess.run(command,cwd=ROOT,env=environment,stdout=log,stderr=subprocess.STDOUT)
    row.update(returncode=result.returncode,completed_utc=datetime.now(timezone.utc).isoformat())
    (OUT/"final_progress.json").write_text(json.dumps(status,indent=2))
    if result.returncode:
        raise SystemExit(result.returncode)
    if name=="tests":
        (OUT/"tests.log").write_bytes((OUT/"tests.final.log").read_bytes())
    if name=="evaluate":
        earlier=json.loads((OUT/"progress.json").read_text())
        earlier["completed"]=True
        earlier["evaluation_replaced_by_final_revision"]=True
        (OUT/"progress.json").write_text(json.dumps(earlier,indent=2))
status.update(completed=True,health=json.loads((OUT/"health_gate.json").read_text()))
(OUT/"final_progress.json").write_text(json.dumps(status,indent=2))
