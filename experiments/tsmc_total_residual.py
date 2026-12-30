"""History-conditioned moments of TOTAL lifted transition residuals.

Observe e=z_next-M(z,applied_u), not e minus a previous correction. Whiten
with the saved process covariance at that applied action. A finite window
stores raw observations and whitened first/second moments. Current candidate
covariance maps these locally stationary standardized moments back to lifting
coordinates. No oracle, future transition, or new network is used.

The Gaussian output is a moment approximation to a non-Gaussian residual law.
Joint mean/scatter shrinkage equals normal-inverse-Wishart predictive moments
with kappa mean pseudo-count, nu covariance pseudo-count, and scale nu*I.
Mean-estimation uncertainty is included in joint predictive covariance. The
empty-window fallback is the original head, to avoid an arbitrary cold-start
variance inflation. Cov-only fits the second moment about its fixed zero mean.
"""
from collections import deque
import numpy as np


class TotalResidualWindow:
    def __init__(self,batch_size,dimension,mode='joint',window=20,kappa=100.,nu=100.,static=None):
        if mode not in ('head','mean','cov','joint','static'):raise ValueError(mode)
        if batch_size<1 or dimension<1 or window<1 or min(kappa,nu)<=0:raise ValueError('Invalid dimensions/prior')
        self.n,self.h=batch_size,dimension;self.mode,self.window=mode,int(window)
        self.kappa,self.nu=float(kappa),float(nu);self.static=static
        self.eye=np.eye(dimension);self.reset()

    def reset(self):
        self.history=deque(maxlen=self.window)
        self.sum=np.zeros((self.n,self.h));self.outer=np.zeros((self.n,self.h,self.h))

    def standardized(self):
        if self.mode=='static':
            m,c=self.static
            return np.broadcast_to(m,(self.n,self.h)),np.broadcast_to(c,(self.n,self.h,self.h))
        t=len(self.history)
        if self.mode=='head' or t==0:return np.zeros_like(self.sum),np.broadcast_to(self.eye,self.outer.shape)
        k=t+self.kappa;m=self.sum/k
        if self.mode=='mean':return m,np.broadcast_to(self.eye,self.outer.shape)
        if self.mode=='cov':return np.zeros_like(m),(self.nu*self.eye+self.outer)/(self.nu+t)
        # Scatter plus between-prior/posterior mean term = sum(yy')-ss'/k.
        scatter=self.outer-self.sum[:,:,None]*self.sum[:,None,:]/k
        c=(self.nu*self.eye+scatter)/(self.nu+t)*(1.+1./k)
        return m,.5*(c+c.swapaxes(-1,-2))

    def predict(self,process_covariance):
        r=np.asarray(process_covariance,dtype=float)
        if r.shape[0]!=self.n or r.shape[-2:]!=(self.h,self.h):raise ValueError('Covariance shape')
        L=np.linalg.cholesky(r);m,c=self.standardized()
        if r.ndim==4:m=m[:,None,:];c=c[:,None,:,:]
        return (L@m[...,None])[...,0],L@c@L.swapaxes(-1,-2)

    def update(self,total_residual,process_covariance):
        d=np.asarray(total_residual,dtype=float);r=np.asarray(process_covariance,dtype=float)
        if d.shape!=(self.n,self.h) or r.shape!=(self.n,self.h,self.h):raise ValueError('Observation shape')
        if not np.isfinite(d).all() or not np.isfinite(r).all():raise ValueError('Nonfinite observation')
        y=np.linalg.solve(np.linalg.cholesky(r),d[...,None])[...,0]
        outer=y[:,:,None]*y[:,None,:]
        if len(self.history)==self.window:
            _,_,old,old_outer=self.history[0];self.sum-=old;self.outer-=old_outer
        self.history.append((d.copy(),r.copy(),y,outer));self.sum+=y;self.outer+=outer
        self.outer=.5*(self.outer+self.outer.swapaxes(-1,-2))


def gaussian_metrics(observed,mean,covariance):
    """Proper Gaussian moment score, marginal CRPS, coverage and interval widths."""
    from scipy.special import ndtr
    from scipy.stats import norm,chi2
    h=observed.shape[-1];delta=observed-mean;L=np.linalg.cholesky(covariance)
    white=np.linalg.solve(L,delta[...,None])[...,0];nis=(white**2).sum(-1)
    logdet=2*np.log(np.diagonal(L,axis1=-2,axis2=-1)).sum(-1)
    sd=np.sqrt(np.diagonal(covariance,axis1=-2,axis2=-1));z=delta/sd
    crps=sd*(z*(2*ndtr(z)-1)+2*np.exp(-.5*z*z)/np.sqrt(2*np.pi)-1/np.sqrt(np.pi))
    result=dict(nll=.5*(nis+logdet+h*np.log(2*np.pi)),crps=crps.mean(-1),physical_crps=crps[...,:2].mean(-1),
                observed_mse=(delta**2).mean(-1),nis_per_dim=nis/h)
    for level in (.5,.8,.9,.95):
        tag=str(int(100*level));q=norm.ppf((1+level)/2)
        result['coverage'+tag]=(abs(z)<=q).mean(-1)
        result['physical_coverage'+tag]=(abs(z[...,:2])<=q).mean(-1)
        result['width'+tag]=(2*q*sd).mean(-1)
    result['joint_coverage90']=(nis<=chi2.ppf(.9,h)).astype(float)
    return result
