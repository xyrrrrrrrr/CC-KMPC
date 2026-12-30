"""Small causal filters, including a rolling-window Bayesian linear trend.

Window observations are d_j = r_j + w_j, Cov(w_j)=R_j. In each window,
r_j = a + t_j*v, with t_j=0 at the latest observed transition. Independent
zero-mean priors have Cov(a)=kappa*D and Cov(v)=kappa*D/W**2, where D is
the diagonal mean TRAINING process covariance. This is a local approximation.

The information-form correction is exactly Gaussian conditioning under this
window model. Rebuild the window information (using rolling sufficient sums),
never multiply a previous window posterior by overlapping observations again.
The next-transition prediction is a + beta*v, with its full joint covariance.
No new network, future observations, or true residuals enter the filter.
"""
from collections import deque
import numpy as np


class BatchResidualFilter:
    def __init__(self, training_covariance, batch_size, mode='window_trend',
                 window=15, damping=.5, prior_scale=.001, drift_ratio=0., alpha=.002):
        c=np.asarray(training_covariance,dtype=float)
        if c.ndim!=2 or c.shape[0]!=c.shape[1] or not np.isfinite(c).all():
            raise ValueError('Training covariance must be finite and square')
        if np.any(np.diag(c)<=0) or batch_size<1 or window<2:
            raise ValueError('Positive training diagonal, batch size, and window >= 2 required')
        if mode not in ('off','fixed','kalman','window_level','window_trend'):
            raise ValueError(mode)
        if not (np.isfinite([damping,prior_scale,drift_ratio,alpha]).all()
                and 0<=damping<=1 and prior_scale>0 and drift_ratio>=0 and 0<=alpha<=1):
            raise ValueError('Invalid filter hyperparameters')
        self.mode,self.window,self.damping=mode,int(window),float(damping)
        self.kappa,self.q,self.alpha=prior_scale,drift_ratio,alpha
        self.scale=np.sqrt(np.diag(c));self.n=batch_size;self.h=len(c)
        self.eye=np.eye(self.h);self.reset()

    def reset(self):
        n,h=self.n,self.h
        self.mean=np.zeros((n,h))
        self._mean=np.zeros((n,h))
        self._cov=np.broadcast_to(self.kappa*self.eye,(n,h,h)).copy()
        self.covariance=self._cov*self.scale[:,None]*self.scale[None,:]
        self.posterior_mean=self.mean.copy();self.trend=self.mean.copy()
        self.history=deque(maxlen=self.window)
        self.a0=np.zeros((n,h,h));self.a1=self.a0.copy();self.a2=self.a0.copy()
        self.b0=np.zeros((n,h));self.b1=self.b0.copy()

    def update(self, observed_residual, process_covariance):
        """Observe a completed transition; return forecast for the NEXT one."""
        d=np.asarray(observed_residual,dtype=float);r=np.asarray(process_covariance,dtype=float)
        if d.shape!=(self.n,self.h) or r.shape!=(self.n,self.h,self.h):
            raise ValueError('Residual/covariance dimensions do not match')
        if not np.isfinite(d).all() or not np.isfinite(r).all():
            raise ValueError('Nonfinite observation')
        r=.5*(r+r.swapaxes(-1,-2));np.linalg.cholesky(r)
        if self.mode=='off':return self.mean.copy()
        if self.mode=='fixed':
            self.mean=(1-self.alpha)*self.mean+self.alpha*d
            return self.mean.copy()
        y=d/self.scale;noise=r/self.scale[:,None]/self.scale[None,:]
        if self.mode=='kalman':
            p=self._cov
            gain=np.linalg.solve((p+noise).swapaxes(-1,-2),p.swapaxes(-1,-2)).swapaxes(-1,-2)
            self._mean+=(gain@(y-self._mean)[...,None])[...,0]
            left=self.eye-gain
            posterior=left@p@left.swapaxes(-1,-2)+gain@noise@gain.swapaxes(-1,-2)
            self._cov=.5*(posterior+posterior.swapaxes(-1,-2))+self.q*self.eye
        else:
            precision=np.linalg.solve(noise,np.broadcast_to(self.eye,noise.shape))
            rhs=(precision@y[...,None])[...,0]
            # Shift all old timestamps by -1. The new observation has t=0.
            self.a2+=-2*self.a1+self.a0
            self.a1-=self.a0;self.b1-=self.b0
            if len(self.history)==self.window:
                _,_,old_precision,old_rhs=self.history[0]
                self.a0-=old_precision;self.a1+=self.window*old_precision
                self.a2-=self.window**2*old_precision
                self.b0-=old_rhs;self.b1+=self.window*old_rhs
            self.history.append((d.copy(),r.copy(),precision,rhs))
            self.a0+=precision;self.b0+=rhs
            if self.mode=='window_level':
                info=self.a0+self.eye/self.kappa
                self._cov=np.linalg.solve(info,np.broadcast_to(self.eye,info.shape))
                self._mean=(self._cov@self.b0[...,None])[...,0]
                self.posterior_mean=self._mean*self.scale
            else:
                h=self.h
                info=np.zeros((self.n,2*h,2*h))
                info[:,:h,:h]=self.a0+self.eye/self.kappa
                info[:,:h,h:]=self.a1;info[:,h:,:h]=self.a1
                info[:,h:,h:]=self.a2+self.window**2*self.eye/self.kappa
                info=.5*(info+info.swapaxes(-1,-2))
                joint=np.linalg.solve(info,np.broadcast_to(np.eye(2*h),info.shape))
                posterior=(joint@np.concatenate((self.b0,self.b1),axis=-1)[...,None])[...,0]
                beta=self.damping
                self.posterior_mean=posterior[:,:h]*self.scale
                self.trend=posterior[:,h:]*self.scale
                self._mean=posterior[:,:h]+beta*posterior[:,h:]
                self._cov=joint[:,:h,:h]+beta*(joint[:,:h,h:]+joint[:,h:,:h])+beta**2*joint[:,h:,h:]
        self._cov=.5*(self._cov+self._cov.swapaxes(-1,-2))
        self.mean=self._mean*self.scale
        self.covariance=self._cov*self.scale[:,None]*self.scale[None,:]
        return self.mean.copy()
