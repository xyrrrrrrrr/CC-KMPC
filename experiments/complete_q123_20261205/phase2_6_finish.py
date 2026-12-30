"""Complete final baseline revision, timing and health report before Phase 3."""

from datetime import datetime,timezone
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parent;OUT=ROOT/"results/phase2_6_panda"
env=dict(os.environ,OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1")
progress=dict(scope="Phase2.6 final Filter correction, unit checks and isolated timing",stages=[])
commands=[("tests",[sys.executable,"-m","pytest","tests/test_math_invariants.py","tests/test_panda_coordinates.py","tests/test_panda_qp_units.py","tests/test_phase2_6.py","-v","-s","--junitxml=results/phase2_6_panda/junit.xml"]),
          ("filter_revision",[sys.executable,"-u","phase2_6_panda.py","--stage","evaluate"]),
          ("finalize",[sys.executable,"-u","phase2_6_finalize.py"])]
for name,command in commands:
    row=dict(stage=name,started_utc=datetime.now(timezone.utc).isoformat());progress["stages"].append(row)
    (OUT/"final_progress.json").write_text(json.dumps(progress,indent=2))
    with (OUT/(name+".final.log")).open("w") as log:
        result=subprocess.run(command,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
    row.update(returncode=result.returncode,completed_utc=datetime.now(timezone.utc).isoformat())
    (OUT/"final_progress.json").write_text(json.dumps(progress,indent=2))
    if result.returncode:raise SystemExit(result.returncode)
progress.update(completed=True,health=json.loads((OUT/"health_gate.json").read_text()))
(OUT/"final_progress.json").write_text(json.dumps(progress,indent=2))
