"""Fixed diagonal input units for the identical condensed physical QP."""

import numpy as np
import osqp
from scipy import sparse
from controllers import HardQPInfeasible


class IterationAdaptiveOSQP(osqp.OSQP):
    def setup(self, **options):
        options.update(adaptive_rho=True, adaptive_rho_interval=25)
        self.adaptive_rho_interval_used = 25
        return super().setup(**options)


class StrictCertificateOSQP(IterationAdaptiveOSQP):
    def setup(self, **options):
        options.update(eps_prim_inf=1e-10, eps_dual_inf=1e-10)
        return super().setup(**options)


class DirectHardQP:
    """Eliminate exactly fixed-zero slack variables from the hard filter."""

    def __init__(self, ninput, nconstraints, tolerance=1e-8):
        self.nu, self.ns, self.tolerance = ninput, nconstraints, tolerance
        self.setup_count, self.update_count, self.retry_count = 0, 0, 0
        self.solver, self.previous = None, None
        rows = np.r_[np.arange(ninput), ninput+np.tile(np.arange(nconstraints), ninput)]
        cols = np.r_[np.arange(ninput), np.repeat(np.arange(ninput), nconstraints)]
        self.matrix = sparse.csc_matrix((np.ones(len(rows)), (rows, cols)),
                                        shape=(ninput+nconstraints, ninput))
        self.rows = self.matrix.indices.copy()
        self.cols = np.repeat(np.arange(ninput), np.diff(self.matrix.indptr))

    def reset_warm_start(self):
        self.previous = None
        if self.solver is not None:
            self.solver.update_settings(rho=0.01, max_iter=20000)
            self.solver.warm_start(x=np.zeros(self.nu), y=np.zeros(self.nu+self.ns))

    def solve(self, H, f, G, b, low, high):
        assert np.max(np.abs(H-np.diag(np.diag(H)))) < 1e-14
        D = 1/np.sqrt(np.diag(H))
        scaled = G*D[None]
        norms = np.max(np.abs(scaled), axis=1)
        row_units = np.where(norms > 1e-12, 1/np.minimum(norms, 1), 1)
        scaled = scaled*row_units[:, None]
        values = np.ones(len(self.rows))
        mask = self.rows >= self.nu
        values[mask] = scaled[self.rows[mask]-self.nu, self.cols[mask]]
        q = 2*f*D
        lower = np.r_[low/D, np.full(self.ns, -np.inf)]
        upper = np.r_[high/D, b*row_units]
        if self.solver is None:
            self.matrix.data[:] = values
            self.solver = StrictCertificateOSQP()
            self.solver.setup(P=2*sparse.eye(self.nu, format="csc"), q=q, A=self.matrix,
                l=lower, u=upper, verbose=False, warm_start=True, polish=True,
                eps_abs=self.tolerance, eps_rel=self.tolerance, rho=0.01,
                max_iter=20000, check_termination=10)
            self.setup_count += 1
        else:
            self.solver.update(q=q, Ax=values, l=lower, u=upper)
            self.update_count += 1
        if self.previous is not None:
            self.solver.warm_start(x=self.previous)
        result = self.solver.solve()
        retries = 0
        for rho in (0.1, 1.0, 10.0, 100.0):
            if result.info.status.lower().startswith("primal infeasible"):
                raise HardQPInfeasible("The one-step hard constraints and input box are infeasible")
            if result.info.status_val in (1, 2):
                break
            self.solver.update_settings(rho=rho, max_iter=100000)
            result = self.solver.solve()
            retries += 1; self.retry_count += 1
        if result.info.status.lower().startswith("primal infeasible"):
            raise HardQPInfeasible("The one-step hard constraints and input box are infeasible")
        if result.info.status_val not in (1, 2) or not np.isfinite(result.x).all():
            raise RuntimeError("Hard OSQP %s; iterations %d" % (result.info.status, result.info.iter))
        if retries:
            self.solver.update_settings(max_iter=20000)
        self.previous = result.x.copy()
        action = np.clip(D*result.x, low, high)
        return action, np.maximum(G@action-b, 0), dict(status=result.info.status, iterations=result.info.iter,
            primal_residual=float(result.info.pri_res), dual_residual=float(result.info.dua_res), retries=retries)


class FixedInputUnits:
    """xi=D y with constant D; preserve persistent OSQP and constant G caching."""

    def __init__(self, qp, diagonal=None):
        self.inner = qp
        assert qp.solver is None, "Configure numerical backend before first solve"
        self.inner.solver_factory = IterationAdaptiveOSQP
        self.diagonal = None if diagonal is None else np.asarray(diagonal).copy()
        self.last_G = None
        self.scaled_G = None

    def __getattr__(self, name):
        return getattr(self.inner, name)

    def reset_warm_start(self):
        self.inner.reset_warm_start()

    def solve(self, H, f, G, b, low, high):
        if self.diagonal is None:
            self.diagonal = 1/np.sqrt(np.maximum(np.diag(H), 1e-30))
        D = self.diagonal
        if self.last_G is None or not np.array_equal(self.last_G, G):
            self.scaled_G = G*D[None]
            self.last_G = G.copy()
        y, _, status = self.inner.solve(H*D[:, None]*D[None], f*D,
                                        self.scaled_G, b, low/D, high/D)
        xi = np.clip(D*y, low, high)
        slack = np.maximum(G@xi-b, 0)
        return xi, slack, status


def prepare(controller):
    """Compute a fixed preconditioner offline from nominal horizon curvature."""
    nominal = controller.cached
    if nominal is None:
        nominal = controller.precompute(np.broadcast_to(controller.pair["Bstar"],
                                                        (controller.H, controller.h, controller.m)))
    input_weight = np.tile(np.diag(controller.R), controller.H)
    D = 1/np.sqrt(np.maximum(np.diag(nominal[3])+input_weight, 1e-30))
    controller.qp = FixedInputUnits(controller.qp, D)
    return controller
