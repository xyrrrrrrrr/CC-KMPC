"""Post-hoc mechanism audit on locked window-study trajectories. No tuning.

Paired physical-only conditioning removes physical/learned covariance coupling.
Linearity decomposition uses true historical residuals ONLY as an offline oracle,
separating filtered observation noise from historical signal tracking error.
"""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
from pathlib import Path
import json
import numpy as np
from tsmc_residual_window import BatchResidualFilter

ROOT=Path('results/tsmc_window_study_20261202')

def read(p):return json.loads(p.read_text())

def main():
    chosen=read(ROOT/'selection.json');rows=[];calibration=[]
    for sigma in (.02,.04):
        tag=str(sigma).replace('.','p');spec=chosen[tag]['window_trend']
        kwargs={k:v for k,v in spec.items() if k not in ('id','family')}
        training=np.load(ROOT/f'training_covariance_{tag}.npy')
        for entry in read(ROOT/f'cache_test_{tag}.json'):
            with np.load(ROOT/'cache'/entry['file']) as data:
                d,truth,noise,valid=[data[k] for k in ('d','truth','noise','valid')]
            n=d.shape[1]
            fs={name:BatchResidualFilter(training if name.startswith('full') else training[:2,:2],n,**kwargs)
                for name in ('full','full_signal','physical','physical_signal','physical_exact','physical_exact_signal')}
            predictions={name:[] for name in fs}
            for k in range(len(d)):
                for name,f in fs.items():
                    predictions[name].append(f.mean[:,:2].copy())
                    obs=truth[k] if name.endswith('signal') else d[k]
                    r=noise[k]
                    if not name.startswith('full'):obs=obs[:,:2];r=r[:,:2,:2]
                    if name.startswith('physical_exact'):r=np.broadcast_to(sigma**2*np.eye(2),(n,2,2))
                    f.update(obs,r)
            pred={k:np.array(v) for k,v in predictions.items()}
            for method in ('full','physical','physical_exact'):
                estimate=pred[method];signal=pred[method+'_signal'];noise_est=estimate-signal
                for j in range(n):
                    mask=valid[:,j];r=truth[mask,j,:2];h=estimate[mask,j];hs=signal[mask,j];hn=noise_est[mask,j]
                    row=dict(sigma=sigma,task=entry['task'],mismatch=entry['mismatch'],seed=entry['seed'],trial=j,method=method)
                    row.update(truth_power=(r*r).mean(0).tolist(),mse=((h-r)**2).mean(0).tolist(),estimate_power=(h*h).mean(0).tolist(),
                        estimate_truth_product=(h*r).mean(0).tolist(),signal_only_mse=((hs-r)**2).mean(0).tolist(),
                        filtered_noise_power=(hn*hn).mean(0).tolist(),noise_cross=(2*(hs-r)*hn).mean(0).tolist(),
                        historical_signal_gain=(hs*r).mean(0).tolist())
                    np.testing.assert_allclose(row['mse'],np.array(row['signal_only_mse'])+row['filtered_noise_power']+np.array(row['noise_cross']),atol=1e-14)
                    rows.append(row)
            rphys=noise[:,:,:2,:2][valid]
            calibration.append(dict(sigma=sigma,task=entry['task'],mismatch=entry['mismatch'],seed=entry['seed'],
                marginal_predicted_variance_ratio=(np.diagonal(rphys,axis1=-2,axis2=-1).mean(0)/sigma**2).tolist(),
                physical_covariance_relative_error=float(np.mean(np.linalg.norm(rphys-sigma**2*np.eye(2),axis=(-1,-2)))/(np.sqrt(2)*sigma**2))))
        print('done',sigma,flush=True)
    summary=[]
    for sigma in (.02,.04):
        for method in ('full','physical','physical_exact'):
            for condition in [None,('regulation',0.),('regulation',1.),('tracking',0.),('tracking',1.)]:
                group=[r for r in rows if r['sigma']==sigma and r['method']==method and (condition is None or (r['task'],r['mismatch'])==condition)]
                keys=['truth_power','mse','estimate_power','estimate_truth_product','signal_only_mse','filtered_noise_power','noise_cross','historical_signal_gain']
                s=dict(sigma=sigma,method=method,condition=condition,episodes=len(group))
                for key in keys:s[key]=np.mean([r[key] for r in group],axis=0).tolist()
                s['nmse']=float(np.sum(s['mse'])/np.sum(s['truth_power']))
                s['coordinate_nmse']=(np.array(s['mse'])/s['truth_power']).tolist()
                summary.append(s)
    result=dict(scope='Post-hoc fixed-parameter diagnostic. Oracle signal histories and exact physical covariance are evaluation interventions, not deployable performance results.',
                rows=rows,summary=summary,calibration=calibration)
    (ROOT/'physical_audit.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    for r in summary:
        if r['condition'] is None:print(r,flush=True)

if __name__=='__main__':main()
