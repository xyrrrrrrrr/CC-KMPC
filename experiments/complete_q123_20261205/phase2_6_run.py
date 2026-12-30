"""Durable Phase 2.6 execution with strict completion and health records."""

from datetime import datetime,timezone
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parent
OUT=ROOT/"results/phase2_6_panda";OUT.mkdir(exist_ok=True,parents=True)
env=dict(os.environ,OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1")
progress=dict(scope="Phase2.6 ten-seed Panda; Phase3 conditional on new user health requirements",stages=[])
commands=[("tests",[sys.executable,"-m","pytest","tests/test_math_invariants.py","tests/test_panda_coordinates.py","tests/test_panda_qp_units.py","tests/test_phase2_6.py","-v","-s","--junitxml=results/phase2_6_panda/junit.xml"])]
commands += [(stage,[sys.executable,"-u","phase2_6_panda.py","--stage",stage])
             for stage in ("data","train","validate","tune","evaluate")]
for stage,command in commands:
    row=dict(stage=stage,started_utc=datetime.now(timezone.utc).isoformat());progress["stages"].append(row)
    (OUT/"progress.json").write_text(json.dumps(progress,indent=2))
    with (OUT/(stage+".log")).open("w") as log:
        result=subprocess.run(command,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
    row.update(returncode=result.returncode,completed_utc=datetime.now(timezone.utc).isoformat())
    (OUT/"progress.json").write_text(json.dumps(progress,indent=2))
    if result.returncode:raise SystemExit(result.returncode)
progress["completed"]=True
(OUT/"progress.json").write_text(json.dumps(progress,indent=2))
