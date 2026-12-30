import os, sys, json, importlib, importlib.metadata, pathlib, platform, subprocess
root=pathlib.Path('/home/xyrrrrrrrr/RDKRC2')
out=root/'experiments'/'complete_q123_20261205'
out.mkdir(exist_ok=True)
report={'python':sys.version,'executable':sys.executable,'platform':platform.platform(),'packages':{},'rules':[]}
for name in ('torch','numpy','scipy','osqp','pybullet','mujoco','yaml','pytest','matplotlib','threadpoolctl'):
 try:
  m=importlib.import_module(name)
  report['packages'][name]={'version':str(getattr(m,'__version__','available')),'file':str(getattr(m,'__file__',''))}
 except Exception as e: report['packages'][name]={'error':str(e)}
import torch
torch.set_num_threads(1)
report['torch_threads']=torch.get_num_threads()
report['cuda_available']=torch.cuda.is_available()
report['torch_cuda']=torch.version.cuda
from threadpoolctl import threadpool_info
report['threadpools']=threadpool_info()
for cmd,key in [(['lscpu'],'cpu'),(['free','-h'],'memory'),(['df','-h',str(root)],'disk'),(['nvidia-smi','--query-gpu=name,memory.total,memory.used,utilization.gpu','--format=csv,noheader'],'gpu')]:
 r=subprocess.run(cmd,capture_output=True,text=True)
 report[key]=r.stdout.strip()
report['source_candidates']=[str(p.relative_to(root)) for p in root.rglob('source.tex')]
report['rule_paths']=[str(p.relative_to(root)) for p in root.rglob('AGENTS.md') if '.git' not in p.parts]
report['checkpoint_counts']={x:len(list((root/'results'/x).rglob('*.pt'))) for x in ('rep_verification_20261203','rep_verification_detl2_20261203')}
report['baseline_files']=[str(p.relative_to(root)) for p in root.rglob('*.py') if any(k in p.name.lower() for k in ('dkuc','robust_controller','tube_mpc','panda','duffing'))][:65]
(out/'remote_inventory.json').write_text(json.dumps(report,indent=2,ensure_ascii=False))
print(json.dumps({k:v for k,v in report.items() if k not in ('cpu','threadpools','baseline_files')},indent=2,ensure_ascii=False))
print('CPU model',next(line for line in report['cpu'].splitlines() if '285K' in line))
print('Threadpools',[(p['internal_api'],p['num_threads']) for p in report['threadpools']])
print('Baselines',json.dumps(report['baseline_files']))
