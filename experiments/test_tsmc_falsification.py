"""Meaningful checks of new affine recursion, oracle expectation and direction probes."""
import argparse
import unittest
import numpy as np
from tsmc_control_falsification import ProbeController,make_bank
from tsmc_control_diagnose import BatchController,checkpoint
from tsmc_control_mechanism_audit import moments
from pathlib import Path

ROOT=None
CONF=dict(r=.02,uncertainty=1000.,alpha=.02,horizon=50,qvelocity=.1,static=False)


class Checks(unittest.TestCase):
    def test_affine_gain_against_dense_horizon_qp(self):
        for H in (1,4,10):
            p=ProbeController(checkpoint(ROOT,.02),dict(CONF,horizon=H,uncertainty=0.),affine=True)
            # A small synthetic controllable system embedded in the same API.
            p.A=np.array([[.8,.1],[0.,.9]]);p.B0=np.array([.1,.2]);p.Bb=np.zeros((2,2))
            p.Q=np.diag([2.,.5]);p.Pf=np.diag([3.,1.]);p.R=.3;p.lift=lambda x:np.asarray(x)
            x=np.array([[.2,-.1]]);r=np.array([.01,-.02]);p.rhat=r[None]
            u,_,_=p.action(x,np.zeros(2),np.zeros(2))
            # Build full finite-horizon quadratic in the H inputs by direct rollout.
            def trajectory(us):
                s=x[0].copy();states=[]
                for a in us:
                    states.append(s.copy());s=p.A@s+p.B0*a+r
                return np.r_[np.concatenate(states),s]
            base=trajectory(np.zeros(H));M=np.column_stack([trajectory(np.eye(H)[j])-base for j in range(H)])
            W=np.zeros((2*(H+1),2*(H+1)))
            for k in range(H):W[2*k:2*k+2,2*k:2*k+2]=p.Q
            W[-2:,-2:]=p.Pf
            optimum=-np.linalg.solve(M.T@W@M+p.R*np.eye(H),M.T@W@base)
            np.testing.assert_allclose(u[0]/8,optimum[0],atol=1e-12)

    def test_oracle_and_direction_integrity(self):
        path=checkpoint(ROOT,.02);p=ProbeController(path,CONF,oracle=(.02,1.));p.reset(3)
        x=np.array([[.2,-.4],[.9,1.],[-.3,.2]]);z0=p.lift(np.zeros((1,2)))[0]
        u,pred,_=p.action(x,z0,z0)
        exact,_=moments(p,x,u,.02,1.,16)
        np.testing.assert_allclose(p.true_previous,exact-pred,atol=1e-11)
        p.update(x*100,pred);np.testing.assert_allclose(p.rhat,exact-pred,atol=1e-11)
        bank=make_bank(ROOT,.02,p);q=ProbeController(path,CONF,kind='shuffled_direction',bank=bank)
        z=q.lift(x);actual=BatchController.sensitivity(q,z);sham=q.sensitivity(z)
        np.testing.assert_allclose(np.linalg.norm(actual,axis=(1,2)),np.linalg.norm(sham,axis=(1,2)),rtol=1e-12)
        self.assertGreaterEqual(np.linalg.eigvalsh(sham).min(),-1e-12)

    def test_dynamic_path_unchanged(self):
        path=checkpoint(ROOT,.02);a=BatchController(path,CONF);b=ProbeController(path,CONF)
        a.reset(2);b.reset(2);x=np.array([[.5,.2],[-.2,-.3]]);zr=a.lift(np.zeros((1,2)))[0]
        for _ in range(4):
            ua,pa,sa=a.action(x,zr,zr);ub,pb,sb=b.action(x,zr,zr)
            np.testing.assert_array_equal(ua,ub);np.testing.assert_array_equal(pa,pb)
            a.update(x*.95,pa);b.update(x*.95,pb);x*=.95


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--model-root',type=Path,required=True)
    args,rest=p.parse_known_args();ROOT=args.model_root
    unittest.main(argv=['test_tsmc_falsification.py']+rest)
