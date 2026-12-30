"""CPU warm-started finite-horizon cautious tracking in normalized coordinates."""
import time
import numpy as np
import torch
from scipy.linalg import cho_factor, cho_solve


def sym(a):
    return .5*(a+a.swapaxes(-1,-2))


def cautious_terms(A,B,V,blocks,L,P,n):
    if V is not None:
        return sym((B.T@L@B)*(V.T@P[:n,:n]@V)), np.diag(B.T@L@A@P[:,:n]@V)
    left=L@blocks@P
    return sym(left.reshape(len(B.T),-1)@blocks.reshape(len(B.T),-1).T), (blocks*(L@A@P)).sum((1,2))


class CautiousLQTController:
    def __init__(self,model,head,Q,R,Pf,xmin,xmax,horizon=8,enable_cautious_cov=True,
                 kappa_safe=0.,jacobian_rollout_mode='closed_loop',delta_sigma_v=None,eta_cap=.9,
                 *, initial_gain=None, enable_linear_cautious=True, project_reference=True):
        self.model,self.head=model,head
        self.n,self.h,self.m,self.H=model.n,model.h,model.m,horizon
        self.Q=np.zeros((self.h,self.h))
        self.Pf=self.Q.copy()
        self.Q[:self.n,:self.n]=Q
        if np.shape(Pf) == (self.h, self.h):
            self.Pf = np.asarray(Pf).copy()
        else:
            self.Pf[:self.n,:self.n]=Pf
        self.R,self.lo,self.hi=np.asarray(R),np.asarray(xmin),np.asarray(xmax)
        self.A=model.transition.weight.detach().numpy()
        self.bias=0. if model.transition.bias is None else model.transition.bias.detach().numpy()
        self.blocks=model.blocks.detach().numpy()
        self.cautious,self.kappa,self.cap=enable_cautious_cov,kappa_safe,eta_cap
        self.linear_cautious = enable_linear_cautious
        self.project_reference = project_reference
        self.initial_gain = np.zeros((self.m, self.h)) if initial_gain is None else np.asarray(initial_gain).copy()
        if self.initial_gain.shape != (self.m, self.h):
            raise ValueError("Initial gain must have shape (input dimension, lifted dimension)")
        if jacobian_rollout_mode not in ('closed_loop','open_loop'):
            raise ValueError(jacobian_rollout_mode)
        self.closed=jacobian_rollout_mode=='closed_loop'
        self.shift=delta_sigma_v
        self.reset()

    def reset(self):
        self.u_warm=np.zeros((self.H,self.m))
        self.K_warm = np.repeat(self.initial_gain[None], self.H, axis=0)

    def _backward(self, desired, B, gains, V, jac, cov, cautious, inspect):
        P=L=self.Pf
        s=-P@desired[-1]
        K=np.empty_like(self.K_warm)
        f=np.empty_like(self.u_warm)
        ratios=np.zeros(self.H)
        q_ratios = np.zeros(self.H)
        matrices=[]
        for i in reversed(range(self.H)):
            b=B[i]
            base=self.R/np.outer(gains[i],gains[i])
            dr=np.zeros_like(base)
            q=np.zeros(self.m)
            if cautious and i:
                dr,q=cautious_terms(self.A,b,None if V is None else V[i],self.blocks,L,cov[i],self.n)
                if not self.linear_cautious:
                    q = np.zeros_like(q)
            ratios[i]=np.linalg.norm(dr)/np.linalg.norm(base)
            feedforward = b.T @ s
            q_ratios[i] = np.linalg.norm(q) / max(np.linalg.norm(feedforward), 1e-8)
            eff=base+dr
            S=sym(eff+b.T@P@b)
            shift=s+P@self.bias if not np.isscalar(self.bias) else s
            solution=-cho_solve(cho_factor(S),np.column_stack((b.T@P@self.A,b.T@shift+q)))
            K[i],f[i]=solution[:,:-1],solution[:,-1]
            closed=self.A+b@K[i]
            s=-self.Q@desired[i]+closed.T@shift+K[i].T@q
            P=sym(self.Q+closed.T@P@closed+K[i].T@eff@K[i])
            L=sym(self.Q+jac[i].T@L@jac[i])
            if inspect:
                matrices.append((P,L,dr,S))
        return K, f, L, ratios, q_ratios, matrices

    @torch.no_grad()
    def compute_control(self,x,references,inspect=False,*,compare_nominal=False):
        start=time.perf_counter()
        model,H,n=self.model,self.H,self.n
        z=model.lift(torch.as_tensor(x,dtype=torch.float64))
        states=[z]
        warm=torch.from_numpy(self.u_warm)
        for u in warm:
            states.append(model(states[-1],u))
        trajectory=torch.stack(states)
        prior,after=trajectory[:-1],trajectory[1:]
        gate=None if model.mode=='bilinear' else model.gain_derivatives(prior[:,:n])
        jac=model.predictor_state_jacobian(prior,warm,gate).numpy()
        B=model.coupling(prior).numpy()
        gains=np.ones((H,self.m)) if gate is None else gate[0].numpy()
        V=None if gate is None else gate[1].numpy()
        if self.closed:
            jac=jac+B@self.K_warm
        components=self.head.components(model,prior,warm,after,self.shift)
        noise=self.head.assemble(*components).numpy()
        cov=np.zeros((H+1,self.h,self.h))
        for i in range(H):
            cov[i+1]=sym(jac[i]@cov[i]@jac[i].T+noise[i])
        refs=np.array(references,dtype=float,copy=True)
        if self.project_reference:
            backoff=np.minimum(self.kappa*np.maximum(cov[1:,:n,:n].diagonal(axis1=1,axis2=2),0)**.5,
                               self.cap*(self.hi-self.lo)/2)
            refs[1:]=np.clip(refs[1:],self.lo+backoff,self.hi-backoff)
        desired=model.lift(torch.from_numpy(refs)).numpy()
        mid=time.perf_counter()
        K, f, L, ratios, q_ratios, matrices = self._backward(desired, B, gains, V, jac, cov, self.cautious, inspect)
        end_backward=time.perf_counter()
        state=z
        planned=[]
        for i in range(H):
            gain=1 if gate is None else model.gain(state[:n]).numpy()
            action=np.clip((K[i]@state.numpy()+f[i])/gain,-1,1)
            planned.append(action)
            state=model(state,torch.from_numpy(action))
        self.u_warm=np.stack(planned[1:]+planned[-1:])
        self.K_warm=np.concatenate((K[1:],K[-1:]))
        self.diag=dict(trace=cov[-1].trace(),adj=L.trace(),ratios=ratios,q_ratios=q_ratios,
                       timing=np.array([mid-start,end_backward-mid,time.perf_counter()-start])*1000)
        if inspect:
            self.diag.update(cov=cov,matrices=matrices)
        if compare_nominal:
            nominal_K, nominal_f, *_ = self._backward(desired, B, gains, V, jac, cov, False, False)
            self.diag["matched_nominal"] = np.clip((nominal_K[0] @ z.numpy() + nominal_f[0]) / gains[0], -1., 1.)
        return planned[0]

