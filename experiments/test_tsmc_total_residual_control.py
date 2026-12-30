import unittest
import numpy as np
import torch
from tsmc_total_residual import TotalResidualWindow
from tsmc_total_residual_study import DistributionController,ROOT,PRIOR,checkpoint,read,tag,oracle
from tsmc_control_diagnose import BatchController


class ControlTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.config=read(PRIOR/'selection_0p02.json')['config']
        cls.path=checkpoint(ROOT,.02)

    def test_numpy_head_and_lifting_match_original(self):
        c=DistributionController(self.path,self.config);rng=np.random.default_rng(9)
        x=rng.uniform([-1.,-2.],[1.,2.],(17,2));z=c.lift(x);u=rng.uniform(-1,1,17)
        with torch.no_grad():
            truth=c.scalar.model.covariance(torch.tensor(z),torch.tensor(u[:,None])).numpy()
        np.testing.assert_allclose(c.cov(z,u),truth,atol=1e-12,rtol=1e-10)
        np.testing.assert_allclose(z,np.array([c.scalar.lift(xx) for xx in x]),atol=1e-12)

    def test_zero_correction_no_risk_recovers_original_control(self):
        c=DistributionController(self.path,self.config,dict(mode='head'),behavior='joint_no_risk')
        b=BatchController(self.path,self.config);rng=np.random.default_rng(10);n=9
        x=rng.uniform([-.5,-1.],[.5,1.],(n,2));zr=c.lift(np.array([[.1,.2]]))[0];zn=c.lift(np.array([[.104,.199]]))[0]
        c.reset(n);b.reset(n);u,p,_=c.action(x,zr,zn);v,q,_=b.action(x,zr,zn)
        np.testing.assert_allclose(u,v,atol=2e-7,rtol=1e-8);np.testing.assert_allclose(p,q,atol=1e-8)

    def test_covariance_really_changes_decision_with_known_solution(self):
        c=object.__new__(DistributionController);c.R=.2;c.behavior='distribution';c.filter=TotalResidualWindow(1,1,mode='head')
        c.cov=lambda z,u:((1+.5*u)**2)[...,None,None]
        z=np.zeros((1,1));B=np.ones((1,1));P=np.ones((1,1,1));ff=np.zeros(1);error=np.array([[-.4]])
        nominal=np.array([.4/1.2]);u=c.optimize(z,B,P,ff,error,nominal)
        np.testing.assert_allclose(u,[-.1/1.45],atol=1e-7)
        c.behavior='joint_no_risk';v=c.optimize(z,B,P,ff,error,nominal)
        np.testing.assert_allclose(v,nominal,atol=1e-7)

    def test_applied_input_raw_residual_is_stored(self):
        c=DistributionController(self.path,self.config,dict(mode='joint',window=5,kappa=10.,nu=10.))
        c.reset(2);x=np.array([[.3,.2],[-.3,-.2]]);ref=c.lift(np.zeros((1,2)))[0];u,p,_=c.action(x,ref,ref)
        nxt=x+.01;expected=c.lift(nxt)-p;prior=c.saved_r.copy();c.update(nxt,p)
        raw,r,_,_=c.filter.history[-1];np.testing.assert_array_equal(raw,expected);np.testing.assert_array_equal(r,prior)
        u2,p2,_=c.action(nxt,ref,ref);c.update(nxt+.02,p2)
        np.testing.assert_allclose(c.filter.history[-1][0],c.lift(nxt+.02)-p2,atol=1e-14)
        self.assertEqual(len(c.filter.history),2)

    def test_quadrature_convergence(self):
        c=DistributionController(self.path,self.config);x=np.array([[.8,1.5],[-.4,-.5]]);u=np.array([8.,-5.]);z=c.lift(x)
        p=z@c.A.T+(c.B0+z@c.Bb.T)*(u/8)[:,None]
        m,s=oracle(c,x,u,p,.02,1.,8);mm,ss=oracle(c,x,u,p,.02,1.,12)
        np.testing.assert_allclose(m,mm,atol=1e-9,rtol=1e-7);np.testing.assert_allclose(s,ss,atol=1e-9,rtol=1e-7)


if __name__=='__main__':unittest.main()
