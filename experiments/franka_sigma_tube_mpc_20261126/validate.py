"""Matched, measured-state initialized stochastic Tube MPC experiment.

All optimization inputs are physical velocity commands.  The calibrated
conditional-mean model includes input lifting and epsilon_d.  Its Jacobian,
the future affine feedback, and both uncertainty tubes use the same model.
Each replan starts at the measured state (S_0=0); a shifted plan is a warm
start only.  The joint-window chance design is checked in fresh simulation.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time

for key in ["OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"]:
    os.environ.setdefault(key, "1")
import cvxpy as cp
import numpy as np
import osqp
from scipy import sparse
from scipy.linalg import solve_discrete_are
from scipy.stats import norm

from tube_mpc import Study, BASE, OUT, prepare_models, save_json

N = 10
SIGMA = .005
RISK = .05
ANCILLARY_R_MULTIPLIER = 100.


class MeanModel:
    def __init__(self, study, models):
        self.s, self.m = study, models
        self.layers = []
        for layer in study.net.encode_feature:
            if hasattr(layer, "weight"):
                self.layers.append((layer.weight.detach().numpy(), layer.bias.detach().numpy()))
        self.wg = study.net.gx.weight.detach().numpy()
        self.bg = study.net.gx.bias.detach().numpy()
        coef = models["bias_coef"] / models["bias_scale"][:, None]
        self.A = study.A + coef[:study.h].T
        self.B = study.B + coef[study.h:study.h + study.m].T
        self.C = coef[study.h + study.m:].reshape(20, study.m, study.h)
        self.c = models["bias_intercept"] - models["bias_center"] @ coef

    def features(self, z, jac=False):
        v = np.atleast_2d(z)[:, :self.s.n]
        if jac:
            J = np.broadcast_to(np.eye(self.s.n), (len(v), self.s.n, self.s.n)).copy()
        for w, b in self.layers:
            pre = v @ w.T + b
            if jac:
                J = np.einsum("ab,tbc->tac", w, J) * (pre > 0)[:, :, None]
            v = np.maximum(pre, 0.)
        return (v, J) if jac else v

    def linearize(self, Z, U):
        z, u = Z.T, U.T
        feature, Jfeature = self.features(z, True)
        sigmoid = 1. / (1. + np.exp(-(feature @ self.wg.T + self.bg)))
        gx = .1 + .9 * sigmoid
        Jgx = .9 * (sigmoid * (1. - sigmoid))[:, :, None] * np.einsum("ab,tbc->tac", self.wg, Jfeature)
        xi = u / self.s.input_scale * gx
        L = self.B[None] + np.einsum("tf,fmj->tjm", feature, self.C)
        mean = z @ self.A.T + self.c + np.einsum("tjm,tm->tj", L, xi)
        az = np.broadcast_to(self.A, (len(z), self.s.h, self.s.h)).copy()
        az[:, :, :self.s.n] += np.einsum("tm,fmj,tfn->tjn", xi, self.C, Jfeature)
        az[:, :, :self.s.n] += np.einsum("tjm,tm,tmn->tjn", L, u / self.s.input_scale, Jgx)
        bu = L * (gx / self.s.input_scale)[:, None, :]
        c = mean - np.einsum("tij,tj->ti", az, z) - np.einsum("tij,tj->ti", bu, u)
        return az, bu, c.T, mean.T

    def predict(self, z, u):
        return self.linearize(z[:, None], u[:, None])[3][:, 0]


class Controller:
    def __init__(self, study, models, mode, sigma=SIGMA, ancillary_r=ANCILLARY_R_MULTIPLIER):
        self.s, self.models, self.mode, self.sigma = study, models, mode, sigma
        self.mean = MeanModel(study, models)
        self.ancillary_r = ancillary_r
        self.zeta = norm.ppf(1. - RISK / (2 * N * (7 + 7)))
        self.Q = np.zeros((study.h, study.h))
        self.Q[:study.n, :study.n] = np.diag(study.system.scale) @ study.Q @ np.diag(study.system.scale)
        self.Q += 1e-7 * np.eye(study.h)
        self.R = study.R
        # Terminal cost for the same bias-corrected mean and physical inputs.
        center_z = study.encode(study.system.center)[0]
        a, b, _, _ = self.mean.linearize(center_z[:, None], np.zeros((study.m, 1)))
        try:
            P = solve_discrete_are(a[0], b[0], self.Q, self.R)
            self.P = (P + P.T) / 2
            self.terminal = "DARE of calibrated mean at center"
        except Exception:
            self.P = self.Q.copy()
            self.terminal = "stage cost (DARE unavailable)"
        self.qlo = (study.system.env.joint_low - study.system.center[:7]) / study.system.scale[:7]
        self.qhi = (study.system.env.joint_high - study.system.center[:7]) / study.system.scale[:7]
        self.Z = cp.Variable((study.h, N+1))
        self.U = cp.Variable((study.m, N))
        self.z0 = cp.Parameter(study.h)
        self.ref = cp.Parameter((study.h, N+1))
        self.ap = [cp.Parameter((study.h, study.h)) for _ in range(N)]
        self.bp = [cp.Parameter((study.h, study.m)) for _ in range(N)]
        self.cp = cp.Parameter((study.h, N))
        self.lo = cp.Parameter((7, N)); self.hi = cp.Parameter((7, N))
        self.ub = cp.Parameter((study.m, N), nonneg=True)
        constraints = [self.Z[:, 0] == self.z0]
        objective = 0.
        for i in range(N):
            constraints += [self.Z[:, i+1] == self.ap[i] @ self.Z[:, i] + self.bp[i] @ self.U[:, i] + self.cp[:, i],
                            self.U[:, i] <= self.ub[:, i], -self.U[:, i] <= self.ub[:, i],
                            self.Z[:7, i+1] >= self.lo[:, i], self.Z[:7, i+1] <= self.hi[:, i]]
            objective += cp.quad_form(self.Z[:, i] - self.ref[:, i], cp.psd_wrap(self.Q))
            objective += cp.quad_form(self.U[:, i], self.R)
        objective += cp.quad_form(self.Z[:, N] - self.ref[:, N], cp.psd_wrap(self.P))
        self.problem = cp.Problem(cp.Minimize(objective), constraints)
        self.solver = None
        self.pattern = None
        assert self.problem.is_dpp()

    def feedback(self, A, B):
        P = self.P.copy()
        K = np.zeros((N, self.s.m, self.s.h))
        for i in reversed(range(N)):
            K[i] = -np.linalg.solve(self.ancillary_r * self.R + B[i].T @ P @ B[i], B[i].T @ P @ A[i])
            P = self.Q + A[i].T @ P @ (A[i] + B[i] @ K[i])
            P = (P + P.T) / 2
        return K

    def tubes(self, A, B, K, guess_z):
        s = self.s
        X = s.system.center + guess_z[:s.n, 1:].T * s.system.scale
        feature = s.encode(X, extra=True)[2]
        if self.mode == "state":
            Wdiag = s.variance("innovation", feature, self.sigma)
        elif self.mode == "fixed":
            Wdiag = np.broadcast_to(self.models["fixed_unit_cov"] * self.sigma**2, (N, s.h)).copy()
        else:
            Wdiag = np.zeros((N, s.h))
        S = np.zeros((N+1, s.h, s.h))
        dx = np.zeros((s.h, N+1)); du = np.zeros((s.m, N))
        sx = np.zeros((7, N)); su = np.zeros((s.m, N))
        generators = np.zeros((s.h, 0))
        for i in range(N):
            du[:, i] = np.abs(K[i] @ generators).sum(axis=1)
            su[:, i] = self.zeta * np.sqrt(np.maximum(np.diag(K[i] @ S[i] @ K[i].T), 0.))
            F = A[i] + B[i] @ K[i]
            S[i+1] = F @ S[i] @ F.T + np.diag(Wdiag[i])
            if self.mode != "nominal":
                generators = np.column_stack([F @ generators, np.diag(self.models["d_bound"])])
            dx[:, i+1] = np.abs(generators).sum(axis=1)
            sx[:, i] = self.zeta * np.sqrt(np.maximum(np.diag(S[i+1])[:7], 0.))
        return {"S": S, "dx": dx, "du": du, "sx": sx, "su": su,
                "state_margin": dx[:7, 1:] + sx, "input_margin": du + su,
                "Wdiag": Wdiag, "K": K, "A": A, "B": B}

    def plan(self, z, refs, previous=None):
        # Conditioning on a new measured state resets the prediction error;
        # shifting the old plan never replaces the measured initial condition.
        if previous is None:
            U = np.zeros((self.s.m, N))
            Z = np.empty((self.s.h, N+1)); Z[:, 0] = z
            for i in range(N):
                Z[:, i+1] = self.mean.predict(Z[:, i], U[:, i])
        else:
            Z = np.column_stack([previous[0][:, 1:], previous[0][:, -1]])
            U = np.column_stack([previous[1][:, 1:], previous[1][:, -1]])
            Z[:, 0] = z
        A, B, c, _ = self.mean.linearize(Z[:, :N], U)
        K = self.feedback(A, B)
        diag = self.tubes(A, B, K, Z)
        bound = self.s.system.limit[:, None] - diag["input_margin"]
        diag["input_bound"] = bound
        if np.any(bound < 0.) or np.any(self.qlo[:, None] + diag["state_margin"] > self.qhi[:, None] - diag["state_margin"]):
            return None, "empty_tightening", diag
        self.z0.value = z; self.ref.value = refs; self.cp.value = c
        self.lo.value = self.qlo[:, None] + diag["state_margin"]
        self.hi.value = self.qhi[:, None] - diag["state_margin"]
        self.ub.value = bound
        for i in range(N):
            self.ap[i].value = A[i]; self.bp[i].value = B[i]
        try:
            # Call the installed OSQP 0.6 interface directly: the installed
            # CVXPY adapter targets OSQP 1.x's solve(raise_error=...) signature.
            data, chain, inverse = self.problem.get_problem_data(cp.OSQP)
            P = sparse.triu(data["P"]).tocsc()
            matrix = sparse.vstack([data["A"], data["F"]], format="csc")
            lower = np.r_[data["b"], np.full(len(data["G"]), -np.inf)]
            upper = np.r_[data["b"], data["G"]]
            pattern = (P.indptr.tobytes(), P.indices.tobytes(), matrix.indptr.tobytes(), matrix.indices.tobytes())
            if self.solver is None or pattern != self.pattern:
                self.solver = osqp.OSQP()
                self.solver.setup(P=P, q=data["q"], A=matrix, l=lower, u=upper,
                                  eps_abs=1e-5, eps_rel=1e-5, max_iter=4000,
                                  polish=False, verbose=False)
                self.pattern = pattern
            else:
                self.solver.update(Px=P.data, q=data["q"], Ax=matrix.data, l=lower, u=upper)
            self.problem.unpack_results(self.solver.solve(), chain, inverse)
        except (cp.error.SolverError, ValueError):
            return None, "solver_error", diag
        status = str(self.problem.status)
        if status not in ["optimal", "optimal_inaccurate"]:
            return None, status, diag
        return (self.Z.value.copy(), self.U.value.copy()), status, diag


def rollout(study, models, mode, task, seed, steps, sigma, folder, ancillary_r):
    ref, target, zref = study.reference(task, seed)
    study.reset_simulation(); rng = np.random.default_rng(seed)
    study.system.reset(rng); x = study.system.set(ref[0])
    ctl = Controller(study, models, mode, sigma, ancillary_r) if not mode.startswith("lqr") else None
    lqr_gain = float(mode[3:]) if mode.startswith("lqr") else 1.
    states = [x.copy()]; controls = []; noise = []; ee = []; times = []; status = []
    qmargins = []; umargins = []; latent_trace = []; physical_trace = []; objectives = []
    plan = None; violations = 0; fallback = 0; start = time.time(); cost = 0.
    for k in range(steps):
        z, gx = study.encode(x); ee.append(study.system.env.get_state()[:3])
        refs = zref[np.minimum(np.arange(k, k+N+1), len(zref)-1)].T
        t0 = time.perf_counter()
        if ctl:
            plan_new, solver_status, diag = ctl.plan(z, refs, plan)
            status.append(solver_status)
            qmargins.append(diag["state_margin"]); umargins.append(diag["input_margin"])
            latent_trace.append(diag["Wdiag"][:, study.n:].sum(axis=1))
            physical_trace.append(diag["Wdiag"][:, :study.n].sum(axis=1))
            if plan_new is None:
                fallback += 1; plan = None
                raw_u = study.input_scale * (study.K @ (z - refs[:, 1])) / gx
            else:
                plan = plan_new; raw_u = plan[1][:, 0]
        else:
            raw_u = study.input_scale * (lqr_gain * study.K @ (z - refs[:, 1])) / gx
        times.append(1000 * (time.perf_counter() - t0))
        violations += int(np.count_nonzero(np.abs(raw_u) > study.system.limit + 1e-5))
        u = np.clip(raw_u, -study.system.limit, study.system.limit)
        cost += float((x-ref[k]) @ study.Q @ (x-ref[k]) + u @ study.R @ u)
        xn, v = study.system.step(u, sigma, rng)
        states.append(xn.copy()); controls.append(u.copy()); noise.append(v.copy()); x = xn
    states = np.asarray(states); controls = np.asarray(controls); ee = np.asarray(ee)
    error = x - ref[steps-1]; cost += float(error @ study.Q @ error)
    distance = np.linalg.norm(ee - target[:steps], axis=1)
    q = states[1:, :7]
    qbad = (q < study.system.env.joint_low) | (q > study.system.env.joint_high)
    row = {"mode": mode, "task": task, "seed": seed, "steps": steps, "sigma": sigma,
           "cost": cost, "rmse_mm": float(1000*np.sqrt(np.mean(distance**2))),
           "p95_mm": float(1000*np.quantile(distance,.95)),
           "jitter_rms": float(np.sqrt(np.mean(np.diff(controls, axis=0)**2))),
           "saturation_fraction": float(np.mean(np.abs(controls) >= study.system.limit-1e-5)),
           "preclip_input_violation_count": violations,
           "joint_violation_count": int(qbad.sum()), "solver_failures": fallback,
           "status": {s: status.count(s) for s in sorted(set(status))},
           "median_control_ms": float(np.median(times[min(10,steps-1):])),
           "p95_control_ms": float(np.quantile(times[min(10,steps-1):],.95)),
           "wall_seconds": time.time()-start}
    extra = {}
    if ctl:
        extra = {"state_margin": np.asarray(qmargins), "input_margin": np.asarray(umargins),
                 "latent_trace": np.asarray(latent_trace), "physical_trace": np.asarray(physical_trace)}
        row["mean_future_input_margin"] = float(np.mean(np.asarray(umargins)[:,:,1:]))
        row["mean_terminal_joint_margin_rad"] = float(np.mean(np.asarray(qmargins)[:,:,-1] * study.system.scale[:7]))
        row["terminal_cost"] = ctl.terminal
    folder.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(folder/f"{task}_{mode}_{seed}.npz", states=states, controls=controls,
                        noise=noise, ee=ee, references=ref[:steps], targets=target[:steps],
                        control_ms=times, **extra)
    save_json(folder/f"{task}_{mode}_{seed}.json", row)
    print(json.dumps(row), flush=True)
    return row


def branch_validation(study, models, mode, task, seed, samples, sigma, folder, ancillary_r):
    """Independent 10-step windows under the planned affine feedback policy."""
    ref, target, zref = study.reference(task, seed)
    ctl = Controller(study, models, mode, sigma, ancillary_r)
    rng = np.random.default_rng(seed + 500000)
    rows = []
    for anchor, k in enumerate([100, 700, 1600, 2500]):
        x0 = ref[k].copy() + rng.normal(size=study.n) * study.system.scale * .01
        z0 = study.encode(x0)[0]
        refs = zref[k:k+N+1].T
        result, status, diag = ctl.plan(z0, refs)
        if result is None:
            rows.append({"anchor": k, "status": status}); continue
        Z, U = result
        good_constraints = good_tube = 0; preclip = 0; qbad = 0
        for trial in range(samples):
            study.reset_simulation(); study.system.set(x0)
            x = x0.copy(); okc = okt = True
            for i in range(N):
                z = study.encode(x)[0]
                raw_u = U[:, i] + diag["K"][i] @ (z-Z[:, i])
                ubad = np.any(np.abs(raw_u) > study.system.limit + 1e-5)
                preclip += int(ubad)
                if np.any(np.abs(raw_u-U[:,i]) > diag["input_margin"][:,i] + 1e-5): okt = False
                x, _ = study.system.step(np.clip(raw_u,-study.system.limit,study.system.limit), sigma, rng)
                znext = study.encode(x)[0]
                badq = np.any((x[:7] < study.system.env.joint_low) | (x[:7] > study.system.env.joint_high))
                qbad += int(badq)
                if badq or ubad: okc = False
                if np.any(np.abs(znext[:7]-Z[:7,i+1]) > diag["state_margin"][:,i] + 1e-5): okt = False
            good_constraints += int(okc); good_tube += int(okt)
        row = {"anchor": k, "status": status, "windows": samples,
               "joint_window_constraint_coverage": good_constraints/samples,
               "joint_window_tube_coverage": good_tube/samples,
               "input_violation_steps": preclip, "joint_violation_steps": qbad}
        rows.append(row); print(json.dumps({"branch_mode": mode, **row}), flush=True)
    out = {"mode": mode, "task": task, "rows": rows, "seed": seed}
    folder.mkdir(parents=True, exist_ok=True)
    save_json(folder/f"{task}_{mode}_windows.json", out)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["pilot", "test", "windows", "inspect"])
    p.add_argument("--task", choices=["eight", "star"], default="eight")
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--trials", type=int, default=3)
    p.add_argument("--samples", type=int, default=128)
    p.add_argument("--sigma", type=float, default=SIGMA)
    p.add_argument("--ancillary-r", type=float, default=ANCILLARY_R_MULTIPLIER)
    p.add_argument("--modes", nargs="+", default=["lqr1", "nominal", "fixed", "state"])
    p.add_argument("--summary-name", default="summary.json")
    args = p.parse_args()
    study = Study(BASE); study.load_head(); models = prepare_models(study)
    folder = OUT/args.stage/f"sigma_{args.sigma:g}_r_{args.ancillary_r:g}"/args.task
    try:
        if args.stage == "inspect":
            ctl = Controller(study, models, "state", args.sigma, args.ancillary_r)
            ref, _, zr = study.reference(args.task, 26112611)
            z = zr[0]; result,status,d = ctl.plan(z,zr[:N+1].T)
            print(json.dumps({"status":status,"terminal":ctl.terminal,
                  "input_margin_max":np.max(d['input_margin'],axis=1).tolist(),
                  "deterministic_input_max":np.max(d['du'],axis=1).tolist(),
                  "stochastic_input_max":np.max(d['su'],axis=1).tolist(),
                  "state_margin_max":np.max(d['state_margin'],axis=1).tolist(),
                  "K_max":float(np.max(np.abs(d['K']))),
                  "mean_jacobian_radius":float(max(abs(np.linalg.eigvals(d['A'][0])))),
                  "first_u":result[1][:,0].tolist() if result else None}),flush=True)
            return
        rows=[]
        for mode in args.modes:
            if args.stage == "windows":
                if mode in ["fixed","state"]:
                    rows.append(branch_validation(study,models,mode,args.task,26112651,args.samples,args.sigma,folder,args.ancillary_r))
            else:
                seed0 = 26112611 if args.stage == "pilot" else 26112621
                for seed in range(seed0,seed0+args.trials):
                    rows.append(rollout(study,models,mode,args.task,seed,args.steps,args.sigma,folder,args.ancillary_r))
        save_json(folder/args.summary_name,{"config":vars(args),"rows":rows})
    finally:
        study.system.close()


if __name__ == "__main__":
    main()
