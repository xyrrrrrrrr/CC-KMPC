"""Persistent OSQP in exact diagonal variable/row units for realtime Panda MPC."""

import numpy as np
import osqp
from scipy import sparse
from controllers import HardQPInfeasible


class RealtimeQP:
    def __init__(self, nu, ns, settings, diagonal, hard=False):
        self.nu, self.ns, self.hard = nu, ns, hard
        self.w1, self.w2 = settings["slack_w1"], settings["slack_w2"]
        self.tolerance = settings["eps_abs"]
        self.settings = dict(settings)
        self.D = np.asarray(diagonal).copy()
        self.Ds = (1/self.w1 if settings.get("slack_unit_rule")=="linear_balanced"
                   else 1/np.sqrt(self.w2))
        self.Ds*=settings.get("slack_unit_factor",1.0)
        self.solver, self.previous, self.last_G = None, None, None
        self.setup_count, self.update_count, self.retry_count = 0, 0, 0
        self.scaling_audit = None
        row, col = np.triu_indices(nu)
        if hard:
            prows, pcols = row, col
            size = nu
        else:
            prows = np.r_[row, nu+np.arange(ns)]
            pcols = np.r_[col, nu+np.arange(ns)]
            size = nu+ns
        self.P = sparse.csc_matrix((np.ones(len(prows)),(prows,pcols)),shape=(size,size))
        self.prows = self.P.indices.copy()
        self.pcols = np.repeat(np.arange(size),np.diff(self.P.indptr))
        gr, gc = np.indices((ns,nu))
        rows = np.r_[np.arange(nu),nu+gr.ravel()]
        cols = np.r_[np.arange(nu),gc.ravel()]
        if not hard:
            rows = np.r_[rows,nu+np.arange(ns),nu+ns+np.arange(ns)]
            cols = np.r_[cols,nu+np.arange(ns),nu+np.arange(ns)]
        self.A = sparse.csc_matrix((np.ones(len(rows)),(rows,cols)),
                                   shape=(nu+ns if hard else nu+2*ns,size))
        self.arows = self.A.indices.copy()
        self.acols = np.repeat(np.arange(size),np.diff(self.A.indptr))

    def reset_warm_start(self):
        self.previous = None
        if self.solver is not None:
            self.solver.warm_start(x=np.zeros(self.P.shape[0]),y=np.zeros(self.A.shape[0]))

    def solve(self,H,f,G,b,low,high):
        nu,ns,D = self.nu,self.ns,self.D
        control = self.prows < nu
        pv = np.full(len(self.prows),2*self.w2*self.Ds**2)
        pv[control] = 2*H[self.prows[control],self.pcols[control]]*D[self.prows[control]]*D[self.pcols[control]]
        pv*=self.settings.get("objective_unit_scale",1.0)
        changed = self.last_G is None or not np.array_equal(G,self.last_G)
        if changed:
            scaled_G = G*D[None]
            # A fixed G gives fixed row units and fixed constraint sparsity/data.
            self.row_units = 1/np.maximum(np.max(np.abs(scaled_G),axis=1),self.Ds)
            self.av = np.ones(len(self.arows))
            mask=(self.arows>=nu)&(self.arows<nu+ns)
            gmask=mask&(self.acols<nu)
            self.av[gmask] = scaled_G[self.arows[gmask]-nu,self.acols[gmask]]*self.row_units[self.arows[gmask]-nu]
            smask=mask&(self.acols>=nu)
            self.av[smask]=-self.Ds*self.row_units[self.arows[smask]-nu]
            self.last_G=G.copy()
        q = 2*f*D if self.hard else np.r_[2*f*D,np.full(ns,self.w1*self.Ds)]
        q*=self.settings.get("objective_unit_scale",1.0)
        lower = np.r_[low/D,np.full(ns,-np.inf)]
        upper = np.r_[high/D,b*self.row_units]
        if not self.hard:
            lower=np.r_[lower,np.zeros(ns)];upper=np.r_[upper,np.full(ns,np.inf)]
        if self.solver is None:
            self.P.data[:]=pv;self.A.data[:]=self.av
            self.solver=osqp.OSQP()
            self.solver.setup(P=self.P,q=q,A=self.A,l=lower,u=upper,verbose=False,warm_start=True,
                eps_abs=self.settings["eps_abs"],eps_rel=self.settings["eps_rel"],
                max_iter=self.settings["max_iter"],polish=self.settings.get("polish",False),
                rho=self.settings.get("rho",0.1),adaptive_rho=self.settings.get("adaptive_rho",True),
                adaptive_rho_interval=self.settings.get("adaptive_rho_interval",100),
                eps_prim_inf=1e-8,eps_dual_inf=1e-8,check_termination=10)
            self.setup_count+=1
            if self.scaling_audit is None:
                original=np.linalg.eigvalsh(H)
                scaled=np.linalg.eigvalsh(H*D[:,None]*D[None])
                self.scaling_audit=dict(input_hessian_condition=float(original[-1]/original[0]),
                    scaled_input_hessian_condition=float(scaled[-1]/scaled[0]),
                    whole_hessian_condition_before=float(max(original[-1],self.w2)/min(original[0],self.w2)),
                    whole_hessian_condition_after=float(max(scaled[-1],self.w2*self.Ds**2)/min(scaled[0],self.w2*self.Ds**2)),
                    w1=self.w1,w2=self.w2,slack_physical_per_scaled_unit=self.Ds,
                    input_units=D.tolist(),objective_changed=False)
        else:
            updates=dict(Px=pv,q=q,l=lower,u=upper)
            if changed:updates["Ax"]=self.av
            self.solver.update(**updates);self.update_count+=1
        result=self.solver.solve()
        valid=not ("infeasible" in result.info.status.lower())
        try:
            candidate=np.asarray(result.x,dtype=float)
            valid=valid and candidate.shape==(self.P.shape[0],) and np.isfinite(candidate).all() and np.max(np.abs(candidate))<1e12
        except (TypeError,ValueError):
            valid=False
        if self.hard:
            if not valid or result.info.status.lower().startswith("primal infeasible"):
                raise HardQPInfeasible("hard one-step QP infeasible; use logged common soft restoration")
            xi=np.clip(D*result.x[:nu],low,high)
            violation=float(np.maximum(G@xi-b,0).max())
            if violation>max(2e-5,10*self.tolerance):
                raise HardQPInfeasible("hard one-step QP has no certified feasible iterate within realtime budget")
        else:
            if valid:
                xi=np.clip(D*result.x[:nu],low,high)
            elif self.previous is not None:
                xi=np.clip(self.previous,low,high)
            else:
                xi=np.clip(np.zeros(nu),low,high)
        self.previous=xi.copy()
        slack=np.maximum(G@xi-b,0)
        warning=result.info.status_val not in (1,2)
        return xi,slack,dict(status=result.info.status,iterations=int(result.info.iter),
            primal_residual=float(result.info.pri_res),dual_residual=float(result.info.dua_res),
            retries=0,iteration_limit_warning=warning,finite_iterate_accepted=warning and valid,
            numerical_restoration=not valid,hard_physical_violation=float(slack.max()) if self.hard else 0.0,
            input_projection_max=float(np.max(np.abs(D*result.x[:nu]-xi))) if valid else None)


def prepare_realtime(controller,settings):
    matrices=controller.cached
    if matrices is None:
        matrices=controller.precompute(np.broadcast_to(controller.pair["Bstar"],
                                      (controller.H,controller.h,controller.m)))
    diagonal=1/np.sqrt(np.diag(matrices[3])+np.tile(np.diag(controller.R),controller.H))
    diagonal*=settings.get("input_unit_factor",1.0)
    controller.qp=RealtimeQP(controller.H*controller.m,controller.H*len(controller.plant.gamma),
                             settings,diagonal)
    return controller
