"""Independent checks of conditioning, rolling eviction and causal indexing."""
import unittest
import numpy as np
from tsmc_residual_window import BatchResidualFilter
from tsmc_residual_filter_lite import ResidualFilter


class WindowTests(unittest.TestCase):
    def test_legacy_equivalence(self):
        rng=np.random.default_rng(91);training=np.diag([2.,.5,1.])
        old=[ResidualFilter(training,1e-4) for _ in range(3)]
        new=BatchResidualFilter(training,3,mode='kalman',prior_scale=1.,drift_ratio=1e-4)
        for _ in range(100):
            a=rng.normal(size=(3,3,3));r=a@a.swapaxes(-1,-2)+.1*np.eye(3)
            d=rng.normal(size=(3,3));new.update(d,r)
            for j,f in enumerate(old):
                f.update(d[j],r[j])
                np.testing.assert_allclose(new.mean[j],f.mean,atol=1e-12)
                np.testing.assert_allclose(new.covariance[j],f.covariance,atol=1e-12)

    def test_window_equals_independent_sequential_conditioning(self):
        rng=np.random.default_rng(72);training=np.diag([2.,.5]);kappa=.03;window=5;beta=.6
        f=BatchResidualFilter(training,1,window=window,damping=beta,prior_scale=kappa)
        data=[]
        for step in range(35):
            a=rng.normal(size=(2,2));r=a@a.T+.1*np.eye(2);d=rng.normal(size=2)
            data.append((d,r));f.update(d[None],r[None])
            # Condition [latest level, slope] from scratch, in physical units.
            p=np.zeros((4,4));p[:2,:2]=kappa*training;p[2:,2:]=kappa*training/window**2
            m=np.zeros(4);recent=data[-window:]
            for j,(obs,noise) in enumerate(recent):
                t=j-len(recent)+1;H=np.concatenate((np.eye(2),t*np.eye(2)),axis=1)
                gain=np.linalg.solve(H@p@H.T+noise,H@p).T
                m+=gain@(obs-H@m);left=np.eye(4)-gain@H
                p=left@p@left.T+gain@noise@gain.T
            G=np.concatenate((np.eye(2),beta*np.eye(2)),axis=1)
            np.testing.assert_allclose(f.mean[0],G@m,atol=1e-11)
            np.testing.assert_allclose(f.covariance[0],G@p@G.T,atol=1e-11)
            self.assertLessEqual(len(f.history),window)

    def test_eviction_and_prefix_causality(self):
        kwargs=dict(training_covariance=np.eye(2),batch_size=1,window=5,prior_scale=.1)
        a,b=BatchResidualFilter(**kwargs),BatchResidualFilter(**kwargs)
        noise=np.eye(2)[None]
        a.update(np.array([[100.,-100.]]),noise);b.update(np.zeros((1,2)),noise)
        for t in range(5):
            d=np.array([[t*.1,-t*.1]]);a.update(d,noise);b.update(d,noise)
        np.testing.assert_allclose(a.mean,b.mean,atol=1e-11)
        np.testing.assert_allclose(a.covariance,b.covariance,atol=1e-11)
        frozen=a.mean.copy();b.update(np.full((1,2),999.),noise)
        np.testing.assert_array_equal(a.mean,frozen)
        a.reset();np.testing.assert_array_equal(a.mean,np.zeros((1,2)))
        self.assertEqual(len(a.history),0)

    def test_linear_trend_prediction(self):
        f=BatchResidualFilter(np.eye(1),1,window=8,prior_scale=1e6,damping=1.)
        for k in range(12):f.update(np.array([[2.+.3*k]]),np.array([[[1e-4]]]))
        np.testing.assert_allclose(f.mean[0,0],2.+.3*12,atol=1e-6)
        self.assertGreater(f.covariance[0,0,0],0.)

    def test_long_run_spd(self):
        rng=np.random.default_rng(32)
        f=BatchResidualFilter(np.diag([2.,.5]),2,window=40,prior_scale=.001)
        for _ in range(2000):
            a=rng.normal(size=(2,2,2));noise=a@a.swapaxes(-1,-2)+.01*np.eye(2)
            f.update(rng.normal(size=(2,2)),noise);np.linalg.cholesky(f.covariance)


if __name__=='__main__':unittest.main()
