import unittest
import numpy as np
from tsmc_total_residual import TotalResidualWindow,gaussian_metrics


class TotalResidualTests(unittest.TestCase):
    def test_empty_and_candidate_conditioning(self):
        rng=np.random.default_rng(1);a=rng.normal(size=(2,7,3,3));r=a@a.swapaxes(-1,-2)+.2*np.eye(3)
        f=TotalResidualWindow(2,3);m,s=f.predict(r)
        np.testing.assert_array_equal(m,np.zeros((2,7,3)))
        np.testing.assert_allclose(s,r,atol=1e-13)

    def test_window_posterior_and_eviction(self):
        rng=np.random.default_rng(2);f=TotalResidualWindow(2,3,window=5,kappa=4.,nu=7.);ys=[]
        for k in range(30):
            a=rng.normal(size=(2,3,3));r=a@a.swapaxes(-1,-2)+.2*np.eye(3);d=rng.normal(size=(2,3))
            ys.append(np.linalg.solve(np.linalg.cholesky(r),d[...,None])[...,0]);f.update(d,r)
            y=np.array(ys[-5:]);n=len(y);avg=y.mean(0);center=y-avg
            scatter=np.einsum('tni,tnj->nij',center,center)+4*n/(4+n)*avg[:,:,None]*avg[:,None,:]
            expected=(7*np.eye(3)+scatter)/(7+n)*(1+1/(4+n))
            m,c=f.standardized();np.testing.assert_allclose(m,y.sum(0)/(n+4),atol=1e-12)
            np.testing.assert_allclose(c,expected,atol=1e-12);np.linalg.cholesky(c)

    def test_causal_prefix_and_raw_residual(self):
        f=TotalResidualWindow(1,2,window=3,kappa=1,nu=1);r=np.eye(2)[None]
        for _ in range(3):f.update(np.ones((1,2)),r)
        before=f.predict(r)[0].copy();np.testing.assert_allclose(before,.75)
        # Querying another candidate never updates history.
        f.predict(4*r);np.testing.assert_array_equal(f.predict(r)[0],before)
        self.assertEqual(len(f.history),3);f.reset();self.assertEqual(len(f.history),0)

    def test_correct_distribution_has_better_score(self):
        rng=np.random.default_rng(3);d=rng.normal(loc=2.,scale=3.,size=(20000,2))
        wrong=gaussian_metrics(d,np.zeros_like(d),np.broadcast_to(np.eye(2),(len(d),2,2)))
        correct=gaussian_metrics(d,np.full_like(d,2.),np.broadcast_to(9*np.eye(2),(len(d),2,2)))
        self.assertLess(correct['nll'].mean(),wrong['nll'].mean())
        self.assertLess(correct['crps'].mean(),wrong['crps'].mean())
        self.assertAlmostEqual(correct['coverage90'].mean(),.9,delta=.01)

    def test_candidate_moments_map_back(self):
        f=TotalResidualWindow(1,2,window=5,kappa=1.,nu=2.)
        for k in range(5):f.update(np.array([[k,-k]]),np.eye(2)[None])
        m,c=f.standardized();L=np.array([[2.,0.],[.4,1.]])
        pred,cov=f.predict((L@L.T)[None]);np.testing.assert_allclose(pred[0],L@m[0])
        np.testing.assert_allclose(cov[0],L@c[0]@L.T)


if __name__=='__main__':unittest.main()
