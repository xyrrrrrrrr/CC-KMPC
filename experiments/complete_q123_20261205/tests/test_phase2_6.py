"""Realtime feasible iterates, exact variable units and interior lookahead."""

import sys
from pathlib import Path
import numpy as np
import pytest
from scipy.optimize import minimize
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from panda_realtime_qp import RealtimeQP
from controllers import HardQPInfeasible
from interior_metrics import interior_moments


def test_realtime_scaled_qp_and_finite_iteration_limit_feasibility():
    settings=dict(slack_w1=50.,slack_w2=1000.,eps_abs=1e-4,eps_rel=1e-4,
                  max_iter=600,polish=False,adaptive_rho_interval=100)
    H=np.diag([0.002,0.2,2.0]);f=np.array([-0.006,-0.3,1.])
    G=np.array([[0.2,0.1,-0.2],[-0.1,0.5,0.1]])
    b=np.array([-0.03,0.02]);low=-np.ones(3);high=np.ones(3)
    qp=RealtimeQP(3,2,settings,1/np.sqrt(np.diag(H)))
    u,s,_=qp.solve(H,f,G,b,low,high)
    def objective(v):
        slack=np.maximum(G@v-b,0)
        return v@H@v+2*f@v+50*slack.sum()+1000*(slack@slack)
    independent=minimize(objective,u,method="SLSQP",bounds=[(-1,1)]*3,
                          options={"ftol":1e-12,"maxiter":2000})
    assert independent.success
    assert objective(u)-independent.fun<2e-3
    assert np.all(G@u-s<=b+1e-12) and np.all(np.abs(u)<=1)
    settings["max_iter"]=1
    limited=RealtimeQP(3,2,settings,1/np.sqrt(np.diag(H)))
    u,s,info=limited.solve(H,f,G,b-2,low,high)
    assert np.isfinite(u).all() and np.all(np.abs(u)<=1)
    assert np.all(G@u-s<=b-2+1e-12)
    assert info["iteration_limit_warning"]
    hard=RealtimeQP(3,2,settings,np.ones(3),hard=True)
    with pytest.raises(HardQPInfeasible):
        hard.solve(np.eye(3),np.zeros(3),np.ones((2,3)),np.full(2,-10.),low,high)


def test_deep_interior_uses_all_future_h_minus_one_reference_points():
    ref=np.array([[0,0],[.1,0],[.2,0],[.8,0],[.1,0],[.1,0],[.1,0]])
    states=ref[:5]+np.array([.01,.02])
    r=interior_moments(states,ref,np.array([-1.,-1.]),np.ones(2),3)
    assert r["standard_interior_steps"]==4
    assert r["deep_interior_steps"]==1
    np.testing.assert_allclose(r["deep_interior_squared_error_sums"],[.0001,.0004])
