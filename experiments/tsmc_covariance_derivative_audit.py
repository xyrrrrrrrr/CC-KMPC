"""Held-out covariance values versus derivatives along the physical lifting manifold."""
import argparse
import itertools
from pathlib import Path
import numpy as np
import torch
from tsmc_control_diagnose import BatchController,checkpoint,write


def truth(model,x,sigma,scale,order):
    nodes,weights=np.polynomial.legendre.leggauss(order)
    offsets=torch.tensor(np.array(list(itertools.product(nodes,repeat=2)))*np.sqrt(3)*sigma)*scale
    w=torch.tensor(np.outer(weights,weights).ravel()/4)
    nominal=x+.02*torch.stack((x[:,1],-9.8*torch.sin(x[:,0])-x[:,1]),-1)
    z=model.lift((nominal[:,None]+offsets)/scale)
    mean=torch.einsum('bph,p->bh',z,w);centered=z-mean[:,None]
    covariance=torch.einsum('bpi,bpj,p->bij',centered,centered,w)
    trace=covariance.diagonal(dim1=-2,dim2=-1).sum(-1)
    grad=torch.autograd.grad(trace.sum(),x,retain_graph=True)[0]
    physical=covariance[:,:2,:2].diagonal(dim1=-2,dim2=-1).sum(-1)
    physical_grad=torch.autograd.grad(physical.sum(),x)[0]
    return covariance.detach().numpy(),grad.detach().numpy(),physical_grad.detach().numpy()


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True)
    p.add_argument('--model-root',type=Path,default=Path('results/tsmc_control_sweep_20261201'));args=p.parse_args()
    torch.set_num_threads(1);records=[]
    config=dict(r=.02,uncertainty=1000.,alpha=0.,horizon=50,qvelocity=.1,static=False)
    for sigma in (.02,.04):
        ctrl=BatchController(checkpoint(args.model_root,sigma),config);model=ctrl.scalar.model;scale=torch.tensor(ctrl.scalar.scale)
        for domain,limits in [('mean_fit',[1.2,2.]),('larger',[2.,4.])]:
            physical=np.random.default_rng(940001).uniform(-np.array(limits),limits,(256,2))
            pv=[];tv=[];pg=[];tg=[];ppg=[];tpg=[]
            for block in np.array_split(physical,8):
                x=torch.tensor(block,requires_grad=True)
                cov=model.covariance(model.lift(x/scale),torch.zeros((len(x),1),dtype=torch.float64))
                trace=cov.diagonal(dim1=-2,dim2=-1).sum(-1)
                grad=torch.autograd.grad(trace.sum(),x,retain_graph=True)[0]
                pt=cov[:,:2,:2].diagonal(dim1=-2,dim2=-1).sum(-1)
                pgrad=torch.autograd.grad(pt.sum(),x)[0]
                c,g,ph=truth(model,torch.tensor(block,requires_grad=True),sigma,scale,8)
                pv.append(cov.detach().numpy());pg.append(grad.detach().numpy());ppg.append(pgrad.detach().numpy())
                tv.append(c);tg.append(g);tpg.append(ph)
            pv,tv,pg,tg,ppg,tpg=[np.concatenate(a) for a in (pv,tv,pg,tg,ppg,tpg)]
            c16,g16,_=truth(model,torch.tensor(physical[:8],requires_grad=True),sigma,scale,16)
            cosine=np.sum(pg*tg,axis=1)/np.maximum(np.linalg.norm(pg,axis=1)*np.linalg.norm(tg,axis=1),1e-30)
            records.append(dict(sigma=sigma,domain=domain,samples=len(physical),
                learned_block_covariance_relative_error=float(np.linalg.norm(pv[:,2:,2:]-tv[:,2:,2:])/np.linalg.norm(tv[:,2:,2:])),
                trace_relative_error=float(np.linalg.norm(np.trace(pv-tv,axis1=1,axis2=2))/np.linalg.norm(np.trace(tv,axis1=1,axis2=2))),
                trace_gradient_relative_error=float(np.linalg.norm(pg-tg)/np.linalg.norm(tg)),
                gradient_cosine_median=float(np.median(cosine)),gradient_cosine_q10=float(np.quantile(cosine,.1)),
                opposite_gradient_fraction=float(np.mean(cosine<0)),
                true_physical_covariance_gradient_rms=float(np.sqrt(np.mean(tpg**2))),
                predicted_physical_covariance_gradient_rms=float(np.sqrt(np.mean(ppg**2))),
                quadrature_covariance_max_error=float(np.max(abs(c16-tv[:8]))),
                quadrature_gradient_max_error=float(np.max(abs(g16-tg[:8])))))
    write(args.output/'covariance_derivative_audit.json',dict(records=records,
        scope='New uniform states; fixed u_ref=0 and nominal plant; exact autodiff through quadrature and deterministic lifting. Checks trace gradient along the physical manifold, not all ambient latent-space derivatives or risk-optimal control.',
        known_physical_covariance='In normalized physical coordinates true process covariance is sigma^2 I, independent of x,u; its gradient is zero.'))
    print('Covariance value/derivative audit completed.')


if __name__=='__main__':main()
