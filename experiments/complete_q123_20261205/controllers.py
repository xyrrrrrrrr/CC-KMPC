"""Manifold DARE, causal OOD estimation and persistent condensed OSQP control."""

from time import perf_counter
import numpy as np
from scipy import sparse
from scipy.linalg import block_diag, solve_discrete_are
from scipy.stats import norm
import osqp


def condense(A, couplings):
    horizon, h, m = couplings.shape
    powers = [np.eye(h)]
    for _ in range(horizon):
        powers.append(A @ powers[-1])
    Mz = np.vstack(powers[1:])
    Mxi = np.zeros((horizon * h, horizon * m))
    for i in range(horizon):
        for j in range(i + 1):
            Mxi[i*h:(i+1)*h, j*m:(j+1)*m] = powers[i-j] @ couplings[j]
    return Mz, Mxi


def terminal_pair(model, Q, R, xstar=None, full_dimension=False):
    n, h = model.n, model.h
    xstar = np.zeros(n) if xstar is None else xstar
    zstar = model.lift(xstar)
    Jphi = np.vstack((np.eye(n), model.jacobian(xstar)))
    C = np.eye(n, h)
    coupling = model.coupling(zstar)
    gain = model.gains(xstar) if model.mode == "control-lifted" else np.ones(model.m)
    Rstar = R / np.outer(gain, gain)
    Ax, Bx = C @ model.A @ Jphi, C @ coupling
    Px = solve_discrete_are(Ax, Bx, Q, Rstar)
    Kx = -np.linalg.solve(Rstar + Bx.T @ Px @ Bx, Bx.T @ Px @ Ax)
    Pf, Kanc = C.T @ Px @ C, Kx @ C
    if full_dimension:
        Pf = solve_discrete_are(model.A, coupling, C.T @ Q @ C, Rstar)
        Kanc = -np.linalg.solve(Rstar + coupling.T @ Pf @ coupling, coupling.T @ Pf @ model.A)
    radius = max(abs(np.linalg.eigvals(C @ (model.A + coupling @ Kanc) @ Jphi)))
    return dict(Pf=Pf, Kanc=Kanc, Px=Px, Kx=Kx, Ax=Ax, Bx=Bx, Jphi=Jphi,
                Bstar=coupling, Rstar=Rstar, radius=float(radius),
                equilibrium_defect=float(np.linalg.norm(C @ model.predict(zstar, np.zeros(model.m)) - xstar)))


class OODEstimator:
    def __init__(self, n, alpha, cap):
        self.alpha, self.cap = alpha, cap
        self.S = np.zeros((n, n))
        self.shift = np.zeros((n, n))

    def update(self, residual, nominal_block):
        self.S = ((1 - self.alpha) * self.S
                  + self.alpha * (np.outer(residual, residual) - nominal_block))
        self.S = (self.S + self.S.T) / 2
        eig, basis = np.linalg.eigh(self.S)
        self.shift = (basis * np.clip(eig, 0, self.cap)) @ basis.T
        self.shift = (self.shift + self.shift.T) / 2
        return self.shift


class HardQPInfeasible(RuntimeError):
    pass


class SoftQP:
    """OSQP with stable CSC sparsity and a constant objective unit conversion."""

    def __init__(self, ninput, nconstraints, w1=1e4, w2=1e5, tolerance=1e-8, hard=False):
        self.nu, self.ns = ninput, nconstraints
        self.w1, self.w2, self.scale = w1, w2, np.sqrt(w2)
        self.objective_scale = 100.0
        self.tolerance = tolerance
        self.hard = hard
        self.solver = None
        self.solver_factory = osqp.OSQP
        self.setup_count, self.update_count, self.retry_count = 0, 0, 0
        self.previous = None
        row, col = np.triu_indices(ninput)
        prows = np.r_[row, ninput + np.arange(nconstraints)]
        pcols = np.r_[col, ninput + np.arange(nconstraints)]
        self.P = sparse.csc_matrix((np.ones(len(prows)), (prows, pcols)),
                                   shape=(ninput+nconstraints, ninput+nconstraints))
        self.pcols = np.repeat(np.arange(ninput+nconstraints), np.diff(self.P.indptr))
        self.prows = self.P.indices.copy()
        grow, gcol = np.indices((nconstraints, ninput))
        arow = np.r_[np.arange(ninput), ninput+grow.ravel(),
                     ninput+np.arange(nconstraints), ninput+nconstraints+np.arange(nconstraints)]
        acol = np.r_[np.arange(ninput), gcol.ravel(), ninput+np.arange(nconstraints),
                     ninput+np.arange(nconstraints)]
        self.constraint_matrix = sparse.csc_matrix(
            (np.ones(len(arow)), (arow, acol)),
            shape=(ninput+2*nconstraints, ninput+nconstraints))
        self.acols = np.repeat(np.arange(ninput+nconstraints), np.diff(self.constraint_matrix.indptr))
        self.arows = self.constraint_matrix.indices.copy()
        self.previous_G = None

    def reset_warm_start(self):
        self.previous = None
        if self.solver is not None:
            self.solver.update_settings(rho=0.01, max_iter=20000)
            self.solver.warm_start(x=np.zeros(self.nu+self.ns),
                                   y=np.zeros(self.nu+2*self.ns))

    def solve(self, H, f, G, b, low, high):
        nu, ns = self.nu, self.ns
        pvalues = np.full(len(self.prows), 2*self.w2/self.scale**2/self.objective_scale)
        control_entries = self.prows < nu
        pvalues[control_entries] = 2 * H[self.prows[control_entries], self.pcols[control_entries]] / self.objective_scale
        avalue = np.ones(len(self.arows))
        constraint_rows = (self.arows >= nu) & (self.arows < nu + ns)
        slack_entries = constraint_rows & (self.acols >= nu)
        avalue[slack_entries] = -1/self.scale
        gentries = constraint_rows & (self.acols < nu)
        avalue[gentries] = G[self.arows[gentries]-nu, self.acols[gentries]]
        q = np.r_[2*f, np.full(ns, self.w1/self.scale)]/self.objective_scale
        lower = np.r_[low, np.full(ns, -np.inf), np.zeros(ns)]
        upper = np.r_[high, b, np.zeros(ns) if self.hard else np.full(ns, np.inf)]
        if self.solver is None:
            self.P.data[:] = pvalues
            self.constraint_matrix.data[:] = avalue
            self.solver = self.solver_factory()
            self.solver.setup(P=self.P, q=q, A=self.constraint_matrix, l=lower, u=upper,
                              warm_start=True, verbose=False, eps_abs=self.tolerance,
                              eps_rel=self.tolerance, max_iter=20000, polish=True,
                              adaptive_rho=False, rho=0.01, check_termination=10)
            self.setup_count += 1
        else:
            updates = dict(Px=pvalues, q=q, l=lower, u=upper)
            if not np.array_equal(G, self.previous_G):
                updates["Ax"] = avalue
            self.solver.update(**updates)
            self.update_count += 1
        self.previous_G = G.copy()
        if self.previous is not None:
            self.solver.warm_start(x=self.previous)
        solution = self.solver.solve()
        if self.hard and solution.info.status.lower().startswith("primal infeasible"):
            raise HardQPInfeasible("The one-step safety QP has no feasible box-constrained action")
        retries = 0
        # Retry the identical strictly convex problem with a different ADMM
        # penalty. Keep the solver object and preserve the requested tolerance.
        for rho in (0.1, 1.0, 10.0, 100.0):
            if solution.info.status_val in (1, 2) and np.isfinite(solution.x).all():
                break
            self.solver.update_settings(rho=rho, max_iter=100000)
            solution = self.solver.solve()
            if self.hard and solution.info.status.lower().startswith("primal infeasible"):
                raise HardQPInfeasible("The one-step safety QP has no feasible box-constrained action")
            self.retry_count += 1
            retries += 1
        if solution.info.status_val not in (1, 2) or not np.isfinite(solution.x).all():
            raise RuntimeError("OSQP %s, iterations %d, primal %.3g, dual %.3g" %
                               (solution.info.status, solution.info.iter,
                                solution.info.pri_res, solution.info.dua_res))
        if retries:
            self.solver.update_settings(max_iter=20000)
        self.previous = solution.x.copy()
        xi = np.clip(solution.x[:nu], low, high)
        slack = np.maximum(G @ xi - b, 0)
        return xi, slack, dict(status=solution.info.status, iterations=solution.info.iter,
                               primal_residual=float(solution.info.pri_res),
                               dual_residual=float(solution.info.dua_res), retries=retries)


class KMPC:
    def __init__(self, model, covariance, plant, controller, horizon=None, risk=None,
                 ood=False, deterministic=False, quantile="gaussian", terminal="manifold",
                 fixed_margin=None, eso=False, eso_gain=0.2):
        self.model, self.covariance, self.plant = model, covariance, plant
        self.H = horizon or plant.config.get("horizon", controller["horizon"])
        self.n, self.m, self.h = model.n, model.m, model.h
        self.Q = np.diag(plant.config["q_diagonal"])
        self.R = np.diag(plant.config["r_diagonal"])
        pair = terminal_pair(model, self.Q, self.R, full_dimension=(terminal == "full"))
        self.pair, self.Pf, self.Kanc = pair, pair["Pf"], pair["Kanc"]
        self.QH = block_diag(*([np.diag(np.r_[plant.config["q_diagonal"],
                                            np.zeros(self.h-self.n)])] * (self.H-1) + [self.Pf]))
        self.CGamma = np.kron(np.eye(self.H), np.c_[plant.Gamma, np.zeros((len(plant.gamma), self.h-self.n))])
        self.alpha = controller["alpha_ewma"]
        self.cap = plant.config["ood_eigenvalue_cap"]
        self.ood_enabled, self.eso_enabled = ood, eso
        self.eso_gain = eso_gain
        epsilon = controller["risk_per_face"] if risk is None else risk
        self.kappa = 0.0 if deterministic else (
            norm.ppf(1-epsilon) if quantile == "gaussian" else np.sqrt((1-epsilon)/epsilon))
        self.fixed_margin = fixed_margin
        self.midpoint_guard = controller.get("midpoint_guard", False)
        self.midpoint_reserve = controller.get("midpoint_reserve_fraction", 0.01)
        if self.midpoint_guard:
            np.testing.assert_array_equal(self.plant.Gamma, np.r_[np.eye(self.n), -np.eye(self.n)])
        self.qp = SoftQP(self.H*self.m, self.H*len(plant.gamma),
                         controller["slack_w1"], controller["slack_w2"],
                         controller.get("eps_abs", 1e-8))
        self.cached = None
        if model.mode == "control-lifted":
            self.cached = self.precompute(np.broadcast_to(model.B, (self.H, self.h, self.m)))
        self.reset()

    def reset(self):
        self.warm = np.zeros((self.H, self.m))
        self.ood = OODEstimator(self.n, self.alpha, self.cap)
        self.previous_prediction = None
        self.previous_block = None
        self.observer = np.zeros(self.n)
        self.info = {}
        self.qp.reset_warm_start()

    def precompute(self, couplings):
        Mz, Mxi = condense(self.model.A, couplings)
        weighted = Mxi.T @ self.QH
        return Mz, Mxi, weighted, weighted @ Mxi, self.CGamma @ Mxi

    def guard_margins(self, margins):
        if not self.midpoint_guard:
            return margins, dict(midpoint_guard_pairs=0, corridor_crossing_pairs=0)
        n = self.n
        width = self.plant.safe_high-self.plant.safe_low
        crossings = np.asarray(margins)[..., :n]+np.asarray(margins)[..., n:] > width
        ceiling = (1-self.midpoint_reserve)*width/2
        guarded = np.minimum(margins, np.tile(ceiling, 2))
        touched = ((guarded[..., :n] != margins[..., :n])
                   | (guarded[..., n:] != margins[..., n:]))
        return guarded, dict(midpoint_guard_pairs=int(touched.sum()),
                             corridor_crossing_pairs=int(crossings.sum()))

    def compute(self, x, reference):
        start = perf_counter()
        model = self.model
        if self.previous_prediction is not None:
            residual = x - self.previous_prediction
            if self.ood_enabled:
                self.ood.update(residual, self.previous_block)
            if self.eso_enabled:
                self.observer = (1-self.eso_gain)*self.observer + self.eso_gain*residual
        z = model.lift(x)
        states = [z]
        couplings, gains, covariances, training_blocks = [], [], [], []
        Sigma = np.zeros((self.h, self.h))
        for u in self.warm:
            current = states[-1]
            following = model.predict(current, u)
            B = model.coupling(current)
            gain = model.gains(current[:self.n]) if model.mode == "control-lifted" else np.ones(self.m)
            couplings.append(B)
            gains.append(gain)
            if self.kappa:
                process, training = self.covariance.evaluate(model, current, u, following,
                                                            self.ood.shift if self.ood_enabled else None)
                closed = model.state_jacobian(current, u) + B @ self.Kanc
                Sigma = closed @ Sigma @ closed.T + process
                Sigma = (Sigma + Sigma.T) / 2
                covariances.append(Sigma[:self.n, :self.n].copy())
                training_blocks.append(training)
            states.append(following)
        Mz, Mxi, weighted, base_hessian, G = self.cached or self.precompute(np.stack(couplings))
        base = Mz @ z
        if self.eso_enabled:
            # A held disturbance estimate is rolled through the same lifted A.
            disturbance = np.r_[self.observer, model.jacobian(x) @ self.observer]
            accumulated = np.zeros(self.h)
            for i in range(self.H):
                accumulated = model.A @ accumulated + disturbance
                base[i*self.h:(i+1)*self.h] += accumulated
        lifted_reference = np.stack([model.lift(r) for r in reference[1:self.H+1]]).ravel()
        gains = np.stack(gains)
        input_weight = (np.diag(self.R) / gains**2).ravel()
        H = base_hessian + np.diag(input_weight)
        f = weighted @ (base - lifted_reference)
        if self.fixed_margin is not None:
            margins = np.broadcast_to(self.fixed_margin, (self.H, len(self.plant.gamma)))
        elif self.kappa:
            covariances = np.stack(covariances)
            variances = np.einsum("li,kij,lj->kl", self.plant.Gamma, covariances, self.plant.Gamma)
            margins = self.kappa * np.sqrt(np.maximum(variances, 0))
        else:
            margins = np.zeros((self.H, len(self.plant.gamma)))
        margins, guard_info = self.guard_margins(margins)
        b = np.tile(self.plant.gamma, self.H) - margins.ravel() - self.CGamma @ base
        bound = (gains*self.plant.limit).ravel()
        before_qp = perf_counter()
        xi, slack, status = self.qp.solve(H, f, G, b, -bound, bound)
        after_qp = perf_counter()
        actions = np.clip(xi.reshape(self.H, self.m) / gains, -self.plant.limit, self.plant.limit)
        action = actions[0]
        self.warm = np.concatenate((actions[1:], actions[-1:]))
        self.previous_prediction = model.predict(z, action)[:self.n]
        if self.ood_enabled:
            _, self.previous_block = self.covariance.evaluate(model, z, action)
        finish = perf_counter()
        self.info = dict(total_ms=1000*(finish-start), qp_ms=1000*(after_qp-before_qp),
                         shift=self.ood.shift.copy(), slack_max=float(slack.max()),
                         margin_max=float(margins.max()), **guard_info, **status)
        return action


class OneStepFilter:
    def __init__(self, nominal, covariance, risk=0.05):
        self.nominal, self.covariance = nominal, covariance
        self.model, self.plant = nominal.model, nominal.plant
        self.H = nominal.H
        self.kappa = norm.ppf(1-risk)
        self.filter_r_diagonal = np.diag(nominal.R).copy()
        weights = dict(w1=nominal.qp.w1, w2=nominal.qp.w2,
                       tolerance=nominal.qp.tolerance)
        self.qp = SoftQP(self.model.m, len(self.plant.gamma), hard=True, **weights)
        self.restoration = SoftQP(self.model.m, len(self.plant.gamma), **weights)
        self.info = {}

    def reset(self):
        self.nominal.reset()
        self.qp.reset_warm_start()
        self.restoration.reset_warm_start()

    def compute(self, x, reference):
        start = perf_counter()
        proposed = self.nominal.compute(x, reference)
        model = self.model
        z = model.lift(x)
        predicted = model.predict(z, proposed)
        covariance, _ = self.covariance.evaluate(model, z, proposed, predicted)
        physical = covariance[:model.n, :model.n]
        gain = model.gains(x) if model.mode == "control-lifted" else np.ones(model.m)
        B = model.coupling(z)[:model.n]
        G = self.plant.Gamma @ B
        margin = self.kappa*np.sqrt(np.maximum(np.einsum("li,ij,lj->l", self.plant.Gamma, physical,
                                                        self.plant.Gamma), 0))
        margin, guard_info = self.nominal.guard_margins(margin)
        b = self.plant.gamma - margin - self.plant.Gamma @ (model.A @ z)[:model.n]
        cost = self.filter_r_diagonal / gain**2
        low, high = -self.plant.limit*gain, self.plant.limit*gain
        t0 = perf_counter()
        hard_infeasible = False
        try:
            xi, slack, status = self.qp.solve(np.diag(cost), -cost*proposed*gain, G, b, low, high)
        except HardQPInfeasible:
            # Log every impossible one-step constraint and restore feasibility
            # using the same documented soft constraint penalty as the MPC.
            hard_infeasible = True
            xi, slack, status = self.restoration.solve(
                np.diag(cost), -cost*proposed*gain, G, b, low, high)
        t1 = perf_counter()
        action = np.clip(xi / gain, -self.plant.limit, self.plant.limit)
        status["iteration_limit_warning"] = bool(status.get("iteration_limit_warning", False)
                                                  or self.nominal.info.get("iteration_limit_warning", False))
        self.info = dict(total_ms=1000*(perf_counter()-start),
                         qp_ms=self.nominal.info["qp_ms"] + 1000*(t1-t0),
                         shift=np.zeros((model.n, model.n)), slack_max=float(slack.max()),
                         hard_filter_infeasible=hard_infeasible, **guard_info, **status)
        return action
