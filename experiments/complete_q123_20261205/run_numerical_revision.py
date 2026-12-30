from pathlib import Path
import subprocess,os,json,sys,datetime
root=Path(__file__).resolve().parent
out=root/'results/phase2_v2'
env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
progress={'revision':'qp_units_v1','scope':'Phase 1 and 2 only','stages':[]}
commands=[('tests',[sys.executable,'-m','pytest','tests/test_math_invariants.py','-v','-s','--junitxml=results/phase1/junit.xml']),('tune_baselines',[sys.executable,'-u','tune_baselines.py']),('evaluate',[sys.executable,'-u','run_phase2.py','--stage','evaluate']),('sensitivity',[sys.executable,'-u','run_phase2.py','--stage','sensitivity'])]
for name,args in commands:
 row={'stage':name,'start':datetime.datetime.now(datetime.timezone.utc).isoformat()};progress['stages'].append(row);(out/'revision_progress.json').write_text(json.dumps(progress,indent=2))
 with (out/(name+'_revision.log')).open('w') as log:r=subprocess.run(args,cwd=root,env=env,stdout=log,stderr=subprocess.STDOUT)
 row['returncode']=r.returncode;row['end']=datetime.datetime.now(datetime.timezone.utc).isoformat();(out/'revision_progress.json').write_text(json.dumps(progress,indent=2))
 if r.returncode:raise SystemExit(r.returncode)
progress['completed']=True;(out/'revision_progress.json').write_text(json.dumps(progress,indent=2))
