"""Offline training-route, residual decomposition and isolated runtime audit.

True simulator moments are used ONLY for offline residual diagnostics, never
passed to a controller or used to select control parameters.
"""
import argparse
import json
import os
from pathlib import Path
import time
for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key]='1'
import numpy as np
import torch
from tsmc_control_validate import Controller, riccati_gains
from tsmc_control_diagnose import read, write, tag, checkpoint, BatchController


def architecture(args):
    c = Controller(checkpoint(args.model_root, .02)); model = c.model
    model.requires_grad_(True)
    x = torch.tensor([[.2, -.1], [-.3, .2]], dtype=torch.float64)
    z = model.lift(x); u = torch.tensor([[.25], [-.4]], dtype=torch.float64)
    model.mean(z, u, 'bilinear').square().mean().backward()
    gradients = {name: None if p.grad is None else float(p.grad.norm()) for name, p in model.net.named_parameters()
                 if name in ('lA.weight', 'lB0.weight', 'lBbilinear.weight', 'lB.weight', 'gx.weight', 'gx.bias')}
    saved = torch.load(checkpoint(args.model_root, .02), map_location='cpu', weights_only=False)
    rng = np.random.default_rng(620001); physical = rng.uniform([-1.2, -2], [1.2, 2], (2048, 2))
    with torch.no_grad():
        gate = model.net.control_encode(torch.from_numpy(physical/c.scale)).numpy()
    result = dict(checkpoint_mode=saved['config']['mode'], active_bilinear_loss_gradient=gradients,
                  gate_formula='0.1+0.9*sigmoid(gx(features))', gate_bounds=[.1, 1.],
                  gate_range_on_mean_fit_domain=[float(gate.min()), float(gate.max())],
                  manuscript_experiment_gate_bounds=[1., 10.],
                  finding='The current bilinear training objective does not train lB or gx. Current mean repair only fits A/B0/Bbilinear. A paired accuracy comparison with this unused control-lifted branch is invalid.',
                  runtime_dependency='Both modes recompute finite-horizon Riccati because effective Q and/or R depend on state. Constant B alone does not remove this loop.',
                  historical_robust_baselines=dict(noise='Gaussian System.step', integrator='odeint for pendulum',
                                                  checkpoint='different historical trained lifted checkpoint',
                                                  finding='Historical FTSMC/ESO/Hinf curves are not aligned to current bounded-uniform Euler/frozen-mean study; do not merge rankings.',
                                                  ftsmc_code_issue='uses max(abs(cos(theta)),.15), losing actuator sign when cos(theta)<0; an implementation limitation outside the local chart, not a method limitation'))
    write(args.output/'architecture_audit.json', result)
    print(json.dumps(result, indent=2))


def moments(ctrl, states, controls, sigma, mismatch, order):
    points, weight = np.polynomial.legendre.leggauss(order)
    offsets = np.array(list(__import__('itertools').product(points, repeat=2)))*np.sqrt(3)*sigma*ctrl.scalar.scale
    weights = np.outer(weight, weight).ravel()/4
    g, b = 9.8+1.96*mismatch, 1-.3*mismatch
    nominal = states+.02*np.stack((states[:, 1], -g*np.sin(states[:, 0])-b*states[:, 1]+np.cos(states[:, 0])*controls), -1)
    mean, trace = [], []
    for start in range(0, len(states), 64):
        y = nominal[start:start+64, None]+offsets
        lifted = ctrl.lift(y.reshape(-1, 2)).reshape(len(y), len(offsets), -1)
        mu = np.einsum('bph,p->bh', lifted, weights)
        covtrace = np.einsum('bph,p->b', (lifted-mu[:, None])**2, weights)
        mean.append(mu); trace.append(covtrace)
    return np.concatenate(mean), np.concatenate(trace)


def residuals(args):
    selection = read(args.output/'selection.json'); records=[]
    for sigma in (.02, .04):
        for mismatch in (0., 1.):
            condition = f'tracking_sigma_{tag(sigma)}_m_{tag(mismatch)}'
            seed = 510001+2+int(mismatch)
            for method in ('original', 'full_positive'):
                config=selection[tag(sigma)][method]['config']
                ctrl=BatchController(checkpoint(args.model_root, sigma), config)
                folder=args.output/'test'/condition
                sampled=[]; rhat_samples=[]; pred_samples=[]; controls=[]; next_states=[]; leak_steps=[]
                with np.load(folder/f'{method}_{seed}.npz') as data:
                    for j in range(8):
                        count=int(data['counts'][j]); state=data['states'][j,:count+1]; u=data['controls'][j,:count]
                        z=ctrl.lift(state); B=ctrl.B0+z[:-1]@ctrl.Bb.T
                        pred=z[:-1]@ctrl.A.T+B*(u/8)[:,None]
                        rhat=np.zeros(ctrl.A.shape[0]); alpha=config['alpha']
                        for k in range(count):
                            if k>=100 and k%5==0:
                                sampled.append(state[k]); rhat_samples.append(rhat.copy()); pred_samples.append(pred[k]);
                                controls.append(u[k]); next_states.append(state[k+1]); leak_steps.append(k)
                            rhat=(1-alpha)*rhat+alpha*(z[k+1]-pred[k])
                states=np.array(sampled); u=np.array(controls); pred=np.array(pred_samples); estimates=np.array(rhat_samples)
                mu, noise_trace=moments(ctrl,states,u,sigma,mismatch,10)
                checked,_=moments(ctrl,states[:32],u[:32],sigma,mismatch,16)
                rtrue=mu-pred; err=estimates-rtrue
                signal=float(np.mean(np.sum(rtrue**2,axis=1))); noise=float(noise_trace.mean())
                z=ctrl.lift(states); cancellation=[]; true_input=[]; estimated_input=[]
                for j in range(len(states)):
                    B=(ctrl.B0+ctrl.Bb@z[j])[:,None]
                    Q=ctrl.Q+config['uncertainty']*ctrl.sensitivity(z[j:j+1])[0]
                    _,Kr=riccati_gains(ctrl.A,B,Q,np.array([[ctrl.R]]),ctrl.Pf,config['horizon'])
                    correction=B@(Kr@rtrue[j]); residual=rtrue[j]+correction
                    cancellation.append(np.sum(residual**2))
                    true_input.append(float((Kr@rtrue[j])[0]*8)); estimated_input.append(float((Kr@estimates[j])[0]*8))
                records.append(dict(sigma=sigma,mismatch=mismatch,method=method,config=config,samples=len(states),
                                    quadrature_mean_max_check_error=float(np.max(abs(checked-mu[:32]))),
                                    persistent_residual_rms=float(np.sqrt(signal)), innovation_noise_rms=float(np.sqrt(noise)),
                                    residual_to_noise_rms_ratio=float(np.sqrt(signal/noise)),
                                    estimation_relative_rmse=float(np.sqrt(np.mean(np.sum(err**2,axis=1))/max(signal,1e-30))),
                                    ideal_one_step_residual_remaining_ratio=float(np.sqrt(np.mean(cancellation)/max(signal,1e-30))),
                                    estimated_compensation_input_rms=float(np.sqrt(np.mean(np.array(estimated_input)**2))),
                                    oracle_compensation_input_rms=float(np.sqrt(np.mean(np.array(true_input)**2))),
                                    physical_residual_rms=float(np.sqrt(np.mean(np.sum((rtrue[:,:2]*ctrl.scalar.scale)**2,axis=1)))),
                               ))
    write(args.output/'residual_audit.json',dict(scope='Offline quadrature decomposition, eight episodes of first test seed, every fifth step after step 100. Oracle information never used by controllers.',records=records))
    print(json.dumps(records,indent=2))


def timed(fn, count=256):
    for i in range(32): fn(i%count)
    values=[]
    for rep in range(3):
        for i in range(count):
            start=time.perf_counter_ns();fn(i);values.append((time.perf_counter_ns()-start)/1e6)
    return dict(median_ms=float(np.median(values)),p95_ms=float(np.quantile(values,.95)),p99_ms=float(np.quantile(values,.99)),
                max_ms=float(np.max(values)),fraction_above_20ms=float(np.mean(np.array(values)>.02*1000)),calls=len(values))


def latency(args):
    selection=read(args.output/'selection.json'); rng=np.random.default_rng(620002)
    x=rng.uniform([-.8,-.5],[.8,.5],(256,2)); ref=np.zeros(2); results=[]
    # Run after all parallel experiments finish. Scalar online path, not batched throughput.
    for sigma in (.02,.04):
        for method in ('base','full','full_positive','static','original'):
            conf=selection[tag(sigma)][method]['config']
            static=np.load(args.model_root/f'model_sigma_{tag(sigma)}'/'static_sensitivity.npy') if conf['static'] else None
            c=Controller(checkpoint(args.model_root,sigma),horizon=conf['horizon'],r=conf['r'],uncertainty=conf['uncertainty'],residual_alpha=conf['alpha'],static_sensitivity=static)
            c.Q[1,1]=conf['qvelocity']*64;c.Pf=c.Q.copy()
            def call(i):
                u,pred,_=c.action(x[i],ref,ref);c.update(.99*x[i],pred)
            results.append(dict(sigma=sigma,method=method,config=conf,**timed(call)))
    kernels=[]
    c=Controller(checkpoint(args.model_root,.02),horizon=50,uncertainty=1000.,residual_alpha=.02)
    z=np.array([c.lift(a) for a in x])
    for mode in ('bilinear','lifted'):
        c.mode=mode
        coupling=timed(lambda i:c.coupling(z[i]))
        def call(i):
            u,pred,_=c.action(x[i],ref,ref);c.update(.99*x[i],pred)
        kernels.append(dict(mode=mode,coupling=coupling,full_path=timed(call),
                            scope='Runtime-only execution path comparison at identical states/H/Q; control-lifted branch is not a trained accuracy baseline'))
    write(args.output/'latency_audit.json',dict(protocol='Single process, one BLAS/PyTorch thread, identical 256 states, 32 warmup calls, three repeats; full action plus residual update; excludes plant integration.',
                                              selected_controllers=results,mode_runtime_only=kernels))
    print(json.dumps(dict(selected_controllers=results,mode_runtime_only=kernels),indent=2))


def main():
    p=argparse.ArgumentParser();p.add_argument('--model-root',type=Path,default=Path('results/tsmc_control_sweep_20261201'))
    p.add_argument('--output',type=Path,required=True);p.add_argument('--phase',choices=['architecture','residual','latency'],required=True)
    args=p.parse_args();torch.set_num_threads(1)
    if args.phase=='architecture':architecture(args)
    elif args.phase=='residual':residuals(args)
    else:latency(args)


if __name__=='__main__':main()
