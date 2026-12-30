"""Check whether identical covariance distributions induce identical Q_eff.

L(z) -> L(z) O(z), with O orthogonal, leaves the covariance exactly unchanged.
This diagnoses the implemented factor-Jacobian surrogate, not the learned fit.
"""
import argparse
from pathlib import Path
import numpy as np
import torch
from tsmc_control_diagnose import BatchController,checkpoint,read,write,tag


def rotations(z,slope,angle=.7,rank=3):
    a=angle+slope*z[:,0];O=np.broadcast_to(np.eye(rank),(len(z),rank,rank)).copy()
    O[:,0,0]=np.cos(a);O[:,1,1]=np.cos(a);O[:,0,1]=-np.sin(a);O[:,1,0]=np.sin(a)
    G=np.zeros((rank,rank));G[0,1]=-1;G[1,0]=1
    return O,slope*(O@G)


def features(c,z,slope):
    f=c.covariance_features(z,np.zeros(1))[0];h,r=c.model.h,c.model.rank
    O,_=rotations(z[None],slope,rank=r)
    return np.r_[(f[:h*r].reshape(h,r)@O[0]).ravel(),f[h*r:]]


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True)
    p.add_argument('--model-root',type=Path,default=Path('results/tsmc_control_sweep_20261201'))
    p.add_argument('--prior',type=Path,default=Path('results/tsmc_control_diagnose_20261201'))
    args=p.parse_args();torch.set_num_threads(1)
    x=np.random.default_rng(930001).uniform([-1.2,-2],[1.2,2],(256,2));records=[]
    for sigma in (.02,.04):
        config=read(args.prior/'selection.json')[tag(sigma)]['full_positive']['config']
        config=dict(config,alpha=0.)
        ctrl=BatchController(checkpoint(args.model_root,sigma),config);ctrl.reset(len(x));z=ctrl.lift(x)
        h,r=ctrl.scalar.model.h,ctrl.scalar.model.rank
        f,J=zip(*[ctrl.scalar.covariance_features(a,np.zeros(1)) for a in z]);f=np.array(f);J=np.array(J)
        L=f[:,:h*r].reshape(-1,h,r);JL=J[:,:h*r].reshape(-1,h,r,h);JD=J[:,h*r:]
        diag=f[:,h*r:];cov=L@np.swapaxes(L,-1,-2)+np.eye(h)[None]*diag[:,None]**2
        S=np.swapaxes(J,-1,-2)@J
        zr=ctrl.lift(np.zeros((1,2)))[0];ub,_,_=ctrl.action(x,zr,zr)
        for slope in (0.,1.,5.,20.):
            O,dO=rotations(z,slope,rank=r)
            rotated=L@O
            JR=np.einsum('bhri,brs->bhsi',JL,O)
            JR[:,:,:,0]+=L@dO
            JR=JR.reshape(-1,h*r,h)
            Jnew=np.concatenate([JR,JD],axis=1)
            Snew=np.swapaxes(Jnew,-1,-2)@Jnew
            covnew=rotated@np.swapaxes(rotated,-1,-2)+np.eye(h)[None]*diag[:,None]**2
            # Finite-difference check for every dimension at several points.
            checked=[]
            for index in range(4):
                fd=np.column_stack([(features(ctrl.scalar,z[index]+np.eye(h)[k]*1e-6,slope)-
                                     features(ctrl.scalar,z[index]-np.eye(h)[k]*1e-6,slope))/(2e-6) for k in range(h)])
                checked.append(float(np.max(abs(fd-Jnew[index]))))
            assert max(checked)<1e-7
            ctrl.sensitivity=lambda unused:Snew
            un,_,_=ctrl.action(x,zr,zr)
            if slope==0:
                np.testing.assert_allclose(Snew,S,atol=1e-13,rtol=1e-10)
                np.testing.assert_allclose(un,ub,atol=1e-10)
            records.append(dict(sigma=sigma,slope=slope,constant_angle=.7,states=len(x),
                covariance_relative_change=float(np.linalg.norm(covnew-cov)/np.linalg.norm(cov)),
                factor_feature_squared_norm_max_change=float(np.max(abs(np.sum(rotated**2,axis=(1,2))-np.sum(L**2,axis=(1,2))))),
                sensitivity_relative_change=float(np.linalg.norm(Snew-S)/np.linalg.norm(S)),
                input_rms_change=float(np.sqrt(np.mean((un-ub)**2))),
                input_rms_change_relative_to_original=float(np.sqrt(np.mean((un-ub)**2)/np.mean(ub**2))),
                input_max_abs_change=float(np.max(abs(un-ub))),
                derivative_finite_difference_max_error=max(checked)))
    write(args.output/'factor_invariance_audit.json',dict(records=records,
        identity='L_new(z)=L(z)O(z); O(z)O(z)^T=I; same conditional Gaussian and covariance for every z, u',
        scope='Fixed input u_ref=0, no residual, same frozen model and feedback settings. Off-line action sensitivity, not performance tuning or new learned model.',
        interpretation='Factor-Jacobian Gram is invariant to constant orthogonal rotations but not state-dependent rotations. Full scalar trace and its exact derivatives remain invariant. This is a limitation of the chosen Gauss-Newton factor surrogate, not evidence that covariance fits are wrong.'))
    print('Covariance factor invariance audit completed.')


if __name__=='__main__':main()
