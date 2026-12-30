"""Pendulum covariance/residual feasibility study; execute in remote RDKRC2.

The existing mean lift, dynamics, state feedback, physical saturation, and noise
protocol are frozen. Only a copy of the log-variance output layer is fitted to
repeated one-step innovation variances. All calibration and controller selection
seeds are disjoint from the 100 final rollout seeds.
"""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
import numpy as np
import scipy
from scipy.linalg import solve_discrete_are, solve_discrete_lyapunov
from scipy.stats import spearmanr
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments"))
import rkvae

CHECKPOINT = ROOT / "results/e2_pendulum_norm_sampled_z_sigma002_theta2_eta001_200ep_gpu/train/best_lifted.pt"
SIGMA_REF = 0.005
SIGMAS = [0.0, 0.005, 0.02]
ALPHAS = [0.1, 1.0, 10.0]
HORIZON = 200
ETA = 0.05
SEEDS = {"cal_train": 25112501, "cal_validation": 25112502,
         "cal_test": 25112503, "control_validation": 2100001,
         "control_test": 10001, "fit": 25112504}


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def corr(a, b):
    a, b = np.asarray(a).ravel(), np.asarray(b).ravel()
    if np.std(a) < 1e-15 or np.std(b) < 1e-15:
        return None
    value = float(spearmanr(a, b).statistic)
    return value if np.isfinite(value) else None


class Study:
    def __init__(self, out):
        torch.set_num_threads(1)
        torch.manual_seed(SEEDS["fit"])
        self.out = out
        saved = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)
        self.cfg = saved["config"]
        self.epoch = saved["epoch"]
        self.net = rkvae.make_net(self.cfg, "cpu")
        self.net.load_state_dict(saved["model"])
        self.net.eval()
        for p in self.net.parameters():
            p.requires_grad_(False)
        self.system = rkvae.System("damping")
        self.system.scale = np.asarray(self.cfg["scale"])
        self.system.center = np.asarray(self.cfg["center"])
        self.A = self.net.lA.weight.detach().numpy()
        self.B = self.net.lB.weight.detach().numpy()
        self.Binv = np.linalg.pinv(self.B)
        self.Q, self.R, qm, rm, self.input_scale = rkvae.normalized_cost_matrices(
            self.system, self.cfg, "lifted", 0.1)
        qz = np.zeros_like(self.A)
        qz[:2, :2] = qm
        self.P = solve_discrete_are(self.A, self.B, qz, rm)
        self.K = -np.linalg.solve(rm + self.B.T @ self.P @ self.B,
                                 self.B.T @ self.P @ self.A)
        self.zref = self.encode(np.zeros(2))[0]
        self.head = copy.deepcopy(self.net.fc_logvar)
        for p in self.head.parameters():
            p.requires_grad_(True)
        self.h = len(self.A)

    def encode(self, x, extra=False):
        state = np.asarray(x, dtype=float).copy()
        state[..., 0] = rkvae.wrap_angle(state[..., 0])
        xt = torch.as_tensor(self.system.norm(state), dtype=torch.float64)
        with torch.no_grad():
            feat = self.net.activation(self.net.encode_feature(xt))
            mu = self.net.fc_mu(feat)
            rawvar = self.net.fc_logvar(feat).clamp(-20, 10).exp()
            gx = 0.1 + 0.9 * torch.sigmoid(self.net.gx(feat))
            z = torch.cat([xt, mu], dim=-1)
        if extra:
            return z.numpy(), gx.numpy(), feat.numpy(), rawvar.numpy()
        return z.numpy(), gx.numpy()

    def make_calibration(self, size, seed, repeats=128):
        rng = np.random.default_rng(seed)
        states = rng.uniform([-2., -2.], [2., 2.], size=(size, 2))
        # Half of the anchors resolve the neighborhood used for regulation.
        states[:size // 2] = rng.uniform([-.3, -.5], [.3, .5], (size // 2, 2))
        inputs = rng.uniform(-8., 8., size=(size, 1))
        mean_next = []
        for x, u in zip(states, inputs):
            self.system.set(x)
            self.system.env.step(u)
            mean_next.append(self.system.state())
        mean_next = np.asarray(mean_next)
        noise = rng.standard_normal((size, repeats, 2)) * SIGMA_REF * self.system.scale
        repeated_z = self.encode((mean_next[:, None] + noise).reshape(-1, 2))[0]
        repeated_z = repeated_z.reshape(size, repeats, self.h)
        centered = repeated_z - repeated_z.mean(axis=1, keepdims=True)
        empirical_var = centered.var(axis=1, ddof=1)
        z, gx, features, rawvar = self.encode(states, extra=True)
        return {"states": states, "inputs": inputs, "features": features,
                "rawvar": rawvar, "gx": gx, "empirical_var": empirical_var,
                "innovation": centered, "z": z,
                "conditional_mean_next": repeated_z.mean(axis=1)}

    def prepare(self):
        started = time.time()
        data = {}
        for name, size in [("train", 512), ("validation", 128), ("test", 256)]:
            data[name] = self.make_calibration(size, SEEDS["cal_" + name])
            np.savez_compressed(self.out / f"calibration_{name}.npz", **data[name])
        train, validation = data["train"], data["validation"]
        # Unit-sigma variance makes the output portable across tested noise levels.
        target = train["empirical_var"][:, 2:] / SIGMA_REF ** 2
        target_val = validation["empirical_var"][:, 2:] / SIGMA_REF ** 2
        self.unit_mean = target.mean(axis=0)
        self.vae_scale = self.unit_mean / train["rawvar"].mean(axis=0)
        self.d_ref = SIGMA_REF ** 2 * np.r_[np.ones(2), self.unit_mean].mean()
        x = torch.from_numpy(train["features"])
        xv = torch.from_numpy(validation["features"])
        y = torch.from_numpy(target).clamp_min(1e-12)
        yv = torch.from_numpy(target_val).clamp_min(1e-12)
        with torch.no_grad():
            self.head.weight.zero_()
            self.head.bias.copy_(torch.log(torch.from_numpy(self.unit_mean).clamp_min(1e-12)))
        optimizer = torch.optim.Adam(self.head.parameters(), lr=0.02)
        best, best_state, history = float("inf"), None, []
        for epoch in range(1201):
            lv = self.head(x).clamp(-25, 12)
            loss = 0.5 * (lv + y * (-lv).exp()).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            if epoch % 20 == 0:
                with torch.no_grad():
                    lvv = self.head(xv).clamp(-25, 12)
                    score = float(0.5 * (lvv + yv * (-lvv).exp()).mean())
                history.append({"epoch": epoch, "train_nll": float(loss), "validation_nll": score})
                if score < best:
                    best, best_epoch = score, epoch
                    best_state = copy.deepcopy(self.head.state_dict())
        self.head.load_state_dict(best_state)
        self.head.eval()
        torch.save({"head": best_state, "unit_mean": self.unit_mean,
                    "vae_scale": self.vae_scale, "d_ref": self.d_ref,
                    "best_epoch": best_epoch, "history": history}, self.out / "innovation_head.pt")
        reports = {}
        for split, d in data.items():
            reports[split] = self.calibration_report(d)
        write_json(self.out / "calibration_metrics.json", {
            "sigma_ref": SIGMA_REF, "repeats": 128,
            "fit_only": "Copy of fc_logvar; mean encoder, shared features, dynamics, gx and K frozen",
            "target": "Centered repeated next deterministic lifts, divided by sigma_ref^2",
            "state_only_head": "Fits conditional variance averaged over calibration inputs",
            "best_epoch": best_epoch, "d_ref": self.d_ref,
            "reports": reports, "elapsed_s": time.time() - started})
        self.verify_baseline()
        self.nominal_diagnostics()
        print(json.dumps({"stage": "calibration", "test": reports["test"],
                          "seconds": time.time() - started}), flush=True)

    def load_head(self):
        d = torch.load(self.out / "innovation_head.pt", map_location="cpu", weights_only=False)
        self.head.load_state_dict(d["head"])
        self.head.eval()
        self.unit_mean, self.vae_scale, self.d_ref = d["unit_mean"], d["vae_scale"], d["d_ref"]

    def variance(self, method, features, rawvar, sigma):
        if method == "static":
            latent = np.broadcast_to(self.unit_mean, np.shape(rawvar))
        elif method == "vae":
            latent = rawvar * self.vae_scale
        elif method == "innovation":
            with torch.no_grad():
                latent = self.head(torch.as_tensor(features)).clamp(-25, 12).exp().numpy()
        else:
            return np.zeros(np.shape(rawvar)[:-1] + (self.h,))
        return sigma ** 2 * np.concatenate([np.ones(np.shape(rawvar)[:-1] + (2,)), latent], axis=-1)

    def calibration_report(self, d):
        true = d["empirical_var"][:, 2:]
        predictions = {"raw_vae": d["rawvar"]}
        for method in ("static", "vae", "innovation"):
            predictions[method] = self.variance(method, d["features"], d["rawvar"], SIGMA_REF)[:, 2:]
        report = {}
        for name, pred in predictions.items():
            ratio = pred / np.maximum(true, 1e-15)
            per_dim = [corr(pred[:, j], true[:, j]) for j in range(true.shape[1])]
            valid = [r for r in per_dim if r is not None]
            report[name] = {
                "predicted_mean_variance": float(pred.mean()),
                "observed_mean_variance": float(true.mean()),
                "variance_ratio_median": float(np.median(ratio)),
                "log_variance_rmse": float(np.sqrt(np.mean(np.log(ratio) ** 2))),
                "gaussian_nll": float(0.5 * (np.log(np.maximum(pred, 1e-15)) + true / np.maximum(pred, 1e-15)).mean()),
                "trace_spearman": corr(pred.sum(axis=1), true.sum(axis=1)),
                "per_coordinate_spearman_median": float(np.median(valid)) if valid else None,
                "fraction_variance_underpredicted": float(np.mean(ratio < 1)),
            }
        return report

    def rollout(self, method, sigma, seed, broad, eta=ETA, alpha=0., save=None, horizon=HORIZON):
        rng = np.random.default_rng(seed)
        x = self.system.reset(rng, broad=broad, angle_limit=2.)
        residual = np.zeros(self.h)
        previous_weight = np.ones(self.h)
        states, controls, noises, residuals, corrections, weights, times = [x.copy()], [], [], [], [], [], []
        cost, failure = 0., None
        for k in range(horizon):
            start = time.perf_counter()
            z, gx, feature, rawvar = self.encode(x, extra=True)
            correction = -eta * (self.Binv @ (previous_weight * residual))
            xi = self.K @ (z - self.zref) + correction
            u = np.clip(self.input_scale * xi / gx, -self.system.limit, self.system.limit)
            applied_xi = u / self.input_scale * gx
            current_variance = self.variance(method, feature, rawvar, sigma)
            weight = 1. / (1. + alpha / self.d_ref * current_variance)
            elapsed = time.perf_counter() - start
            xn, v = self.system.step(u, sigma, rng)
            zn = self.encode(xn)[0]
            new_residual = zn - (self.A @ z + self.B @ applied_xi)
            new_residual[0] = rkvae.wrap_angle(new_residual[0] * self.system.scale[0]) / self.system.scale[0]
            error = rkvae.tracking_error(x, np.zeros(2), "damping")
            cost += float(error @ self.Q @ error + u @ self.R @ u)
            states.append(xn.copy()); controls.append(u.copy()); noises.append(v.copy())
            residuals.append(new_residual.copy()); corrections.append(correction.copy())
            weights.append(previous_weight.copy()); times.append(elapsed)
            residual, previous_weight, x = new_residual, weight, xn
            if not np.isfinite(x).all() or np.linalg.norm(x) > 1e4:
                failure = "nonfinite_or_norm_above_1e4"
                break
        completed = len(controls) == horizon and failure is None
        error = rkvae.tracking_error(x, np.zeros(2), "damping")
        if completed:
            cost += float(error @ self.Q @ error)
        states, controls = np.asarray(states), np.asarray(controls)
        metric_states = states.copy()
        metric_states[:, 0] = rkvae.wrap_angle(metric_states[:, 0])
        tail_m = float(np.mean(np.sum(metric_states[-20:] ** 2, axis=1)))
        record = {"seed": seed, "completed": completed, "failure": failure,
                  "cost": cost, "tail_m": tail_m, "success": bool(completed and tail_m <= .01),
                  "angle_success": bool(completed and np.all(abs(metric_states[-20:, 0]) <= .1)),
                  "tail_theta_rmse": float(np.sqrt(np.mean(metric_states[-20:, 0] ** 2))),
                  "tail_velocity_rmse": float(np.sqrt(np.mean(metric_states[-20:, 1] ** 2))),
                  "input_energy": float(np.sum(controls ** 2)),
                  "tail_input_diff_rms": float(np.sqrt(np.mean(np.diff(controls[-50:, 0]) ** 2))),
                  "saturation_fraction": float(np.mean(abs(controls[:, 0]) >= 8. - 1e-10)),
                  "correction_rms": float(np.sqrt(np.mean(np.asarray(corrections) ** 2))),
                  "median_controller_ms": float(np.median(times[10:]) * 1000),
                  "max_state_norm": float(np.max(np.linalg.norm(states, axis=1)))}
        if save:
            np.savez_compressed(save, states=states, controls=controls, noise=noises,
                                residual=residuals, correction=corrections,
                                weights=weights, controller_time=times)
        return record

    def verify_baseline(self):
        reports = []
        for eta, tag in [(0., "eta0"), (.05, "eta0p05")]:
            historical = ROOT / "results/e2_pendulum_ablation_sigma005/eta_ablation_lifted" / tag
            expected = json.loads((historical / "metrics.json").read_text())["trials"][0]
            path = self.out / ("baseline_parity_" + tag + ".npz")
            actual = self.rollout("fixed", .005, 2, False, eta=eta, save=path)
            old, new = np.load(historical / "trial_000.npz"), np.load(path)
            check = {"eta": eta, "cost_old": expected["cost"], "cost_new": actual["cost"],
                     "max_state_difference": float(np.max(abs(old["states"] - new["states"]))),
                     "max_input_difference": float(np.max(abs(old["controls"] - new["controls"]))),
                     "noise_exactly_equal": bool(np.array_equal(old["noise"], new["noise"]))}
            reports.append(check)
            assert check["noise_exactly_equal"] and check["max_state_difference"] < 1e-7, check
        write_json(self.out / "baseline_parity.json", reports)

    def nominal_diagnostics(self):
        closed = self.A + self.B @ self.K
        peig = np.linalg.eigvalsh(self.P)
        # The design Q has zero latent weights: detectability does not imply
        # a positive definite Riccati solution. Keep K unchanged and test a
        # separate Lyapunov metric for the Schur nominal matrix.
        pstar = solve_discrete_lyapunov(closed.T, np.eye(self.h))
        pstar_eig = np.linalg.eigvalsh(pstar)
        report = {"P_min_eigenvalue": float(peig.min()),
                  "P_max_eigenvalue": float(peig.max()),
                  "P_numerical_positive_rank": int(np.sum(peig > 1e-10 * peig.max())),
                  "lifted_dimension": self.h,
                  "nominal_linear_spectral_radius": float(max(abs(np.linalg.eigvals(closed)))),
                  "separate_Pstar_min_eigenvalue": float(pstar_eig.min()),
                  "separate_Pstar_max_eigenvalue": float(pstar_eig.max()),
                  "separate_Pstar_nominal_contraction": float(1. / pstar_eig.max()),
                  "separate_Pstar_identity_residual": float(np.linalg.norm(closed.T @ pstar @ closed - pstar + np.eye(self.h))),
                  "B_norm": float(np.linalg.norm(self.B)),
                  "B_pseudoinverse_norm": float(np.linalg.norm(self.Binv)),
                  "gx_range_model": [.1, 1.],
                  "scope": "Unsaturated learned linear model, not a nonlinear stochastic global certificate"}
        write_json(self.out / "nominal_diagnostics.json", report)

    def group(self, tag, method, sigma, n, seed, eta=ETA, alpha=0., save=False):
        directory = self.out / tag / ("sigma" + str(sigma).replace(".", "p"))
        directory.mkdir(parents=True, exist_ok=True)
        rows = []
        for j in range(n):
            rows.append(self.rollout(method, sigma, seed + j, j % 2 == 1, eta, alpha,
                        save=directory / f"trial_{j:03d}.npz" if save else None))
            if (j + 1) % 20 == 0:
                print(f"{tag} sigma={sigma} {j+1}/{n}", flush=True)
        summary = {"tag": tag, "method": method, "sigma": sigma, "eta": eta, "alpha": alpha,
                   "lambda": alpha / self.d_ref, "seed": seed, "trials": n,
                   "completion_percent": 100. * float(np.mean([r["completed"] for r in rows])),
                   "success_percent": 100. * float(np.mean([r["success"] for r in rows])),
                   "rows": rows}
        for key in ("cost", "tail_m", "tail_theta_rmse", "tail_velocity_rmse", "input_energy",
                    "tail_input_diff_rms", "saturation_fraction", "correction_rms", "median_controller_ms"):
            values = [r[key] for r in rows]
            summary[key + "_mean"] = float(np.mean(values))
            summary[key + "_std"] = float(np.std(values))
        write_json(directory / "metrics.json", summary)
        return summary

    def select(self, trials=20):
        all_rows, selected = [], {}
        for method in ("static", "vae", "innovation"):
            candidates = []
            for alpha in ALPHAS:
                rows = [self.group(f"validation/{method}_a{alpha:g}", method, sigma, trials,
                                   SEEDS["control_validation"], alpha=alpha) for sigma in SIGMAS[1:]]
                record = {"method": method, "alpha": alpha,
                          "completion_percent": float(np.mean([r["completion_percent"] for r in rows])),
                          "success_percent": float(np.mean([r["success_percent"] for r in rows])),
                          "tail_m_mean": float(np.mean([r["tail_m_mean"] for r in rows])),
                          "cost_mean": float(np.mean([r["cost_mean"] for r in rows]))}
                candidates.append(record); all_rows.append(record)
                print(json.dumps({"validation": record}), flush=True)
            ranked = sorted(candidates, key=lambda r: (-r["completion_percent"], -r["success_percent"],
                                                       r["tail_m_mean"], r["cost_mean"]))
            selected[method] = ranked[0]["alpha"]
        write_json(self.out / "controller_selection.json", {"selected": selected,
                   "ranking_rule": "completion, success at tail_m<=0.01, tail_m, cost; average two nonzero sigmas",
                   "candidates": all_rows, "seed": SEEDS["control_validation"], "trials": trials})

    def final(self, trials=100):
        selected = json.loads((self.out / "controller_selection.json").read_text())["selected"]
        all_rows = []
        methods = [("none", "fixed", 0., 0.), ("fixed_eta005", "fixed", .05, 0.),
                   ("fixed_eta001", "fixed", .01, 0.)]
        methods += [(m, m, ETA, selected[m]) for m in ("static", "vae", "innovation")]
        for sigma in SIGMAS:
            for name, method, eta, alpha in methods:
                row = self.group("test/" + name, method, sigma, trials,
                                 SEEDS["control_test"], eta, alpha, save=True)
                all_rows.append({k: v for k, v in row.items() if k != "rows"})
                write_json(self.out / "test_summary.json", all_rows)
                print(json.dumps({"test": all_rows[-1]}), flush=True)
        self.paired_report(methods)
        self.injection_report(selected)
        self.plots(all_rows, methods)

    def paired_report(self, methods):
        rng = np.random.default_rng(25112510)
        reports = []
        for sigma in SIGMAS:
            suffix = "sigma" + str(sigma).replace(".", "p")
            fixed = json.loads((self.out / "test/fixed_eta005" / suffix / "metrics.json").read_text())
            for name, _, _, _ in methods:
                current = json.loads((self.out / "test" / name / suffix / "metrics.json").read_text())
                diffs = {}
                for key in ("cost", "tail_m", "tail_input_diff_rms", "success"):
                    diff = np.asarray([float(r[key]) for r in current["rows"]]) - np.asarray([float(r[key]) for r in fixed["rows"]])
                    means = diff[rng.integers(0, len(diff), size=(2000, len(diff)))].mean(axis=1)
                    diffs[key] = {"mean_difference": float(diff.mean()),
                                  "paired_bootstrap_95pct": np.quantile(means, [.025, .975]).tolist()}
                for j in range(len(current["rows"])):
                    a = np.load(self.out / "test" / name / suffix / f"trial_{j:03d}.npz")
                    b = np.load(self.out / "test/fixed_eta005" / suffix / f"trial_{j:03d}.npz")
                    assert np.array_equal(a["noise"], b["noise"])
                    assert np.array_equal(a["states"][0], b["states"][0])
                    assert np.all(a["correction"][0] == 0.)
                    assert np.max(abs(a["controls"])) <= 8. + 1e-12
                reports.append({"method": name, "sigma": sigma, "vs": "fixed_eta005", "paired": diffs})
        write_json(self.out / "paired_comparisons.json", reports)
        write_json(self.out / "execution_checks.json", {"same_initial_states": True,
                   "same_process_noise": True, "zero_initial_compensation": True,
                   "physical_limits_respected": True, "checkpoint_sha256": sha(CHECKPOINT)})

    def injection_report(self, selected):
        d = dict(np.load(self.out / "calibration_test.npz"))
        innovation = d["innovation"]
        reports = []
        for method in ("fixed", "static", "vae", "innovation"):
            variance = self.variance(method, d["features"], d["rawvar"], SIGMA_REF)
            alpha = selected.get(method, 0.)
            w = 1. / (1. + alpha / self.d_ref * variance)
            filtered = innovation * w[:, None, :]
            control_noise = -ETA * (filtered @ self.Binv.T)
            reports.append({"method": method, "alpha": alpha,
                            "lifted_innovation_energy": float(np.sum(filtered ** 2, axis=-1).mean()),
                            "correction_input_innovation_energy": float(np.mean(control_noise ** 2)),
                            "mean_weight_physical": float(w[:, :2].mean()),
                            "mean_weight_latent": float(w[:, 2:].mean())})
        write_json(self.out / "noise_injection.json", reports)

    def plots(self, rows, methods):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        names = [m[0] for m in methods]
        labels = {"none": "No residual", "fixed_eta005": "Fixed eta=.05",
                  "fixed_eta001": "Fixed eta=.01", "static": "Static covariance",
                  "vae": "Rescaled VAE", "innovation": "Innovation covariance"}
        fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
        for ax, key, title in zip(axes, ["tail_m_mean", "cost_mean", "success_percent"],
                                 ["Tail mean squared state", "Physical quadratic cost", "Success (%)"]):
            for name in names:
                values = [next(r[key] for r in rows if r["tag"] == "test/" + name and r["sigma"] == sigma) for sigma in SIGMAS]
                ax.plot(SIGMAS, values, "o-", label=labels[name], ms=4)
            ax.set_xlabel("Process noise std (normalized)")
            ax.set_title(title); ax.grid(alpha=.25)
        axes[0].legend(fontsize=7)
        fig.tight_layout(); fig.savefig(self.out / "control_comparison.png", dpi=180)
        fig.savefig(self.out / "control_comparison.pdf"); plt.close(fig)
        suffix = "sigma0p005"
        fig, axes = plt.subplots(3, 1, figsize=(9, 7), sharex=True)
        for name in ("none", "fixed_eta005", "innovation"):
            d = np.load(self.out / "test" / name / suffix / "trial_000.npz")
            t = np.arange(len(d["states"])) * .02
            axes[0].plot(t, d["states"][:, 0], label=labels[name])
            axes[1].plot(t, d["states"][:, 1], label=labels[name])
            axes[2].plot(t[:-1], d["controls"][:, 0], label=labels[name], alpha=.8)
        for ax, label in zip(axes, ["Angle (rad)", "Velocity (rad/s)", "Input (N)"]):
            ax.set_ylabel(label); ax.grid(alpha=.25)
        axes[0].legend(); axes[-1].set_xlabel("Time (s)")
        fig.tight_layout(); fig.savefig(self.out / "example_trajectory.png", dpi=180)
        fig.savefig(self.out / "example_trajectory.pdf"); plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["prepare", "select", "test"])
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--trials", type=int, default=None)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    study = Study(args.output)
    if args.stage == "prepare":
        files = ["experiments/rkvae.py", "train/Learn_Kovae_with_KlinearEig.py", "utility/Utility.py"]
        write_json(args.output / "protocol.json", {
            "root": str(ROOT), "checkpoint": str(CHECKPOINT), "checkpoint_sha256": sha(CHECKPOINT),
            "checkpoint_epoch": study.epoch, "source_sha256": {f: sha(ROOT / f) for f in files},
            "script_sha256": sha(__file__), "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
            "git_status_before": subprocess.check_output(["git", "status", "--short"], cwd=ROOT, text=True),
            "torch": torch.__version__, "numpy": np.__version__, "scipy": scipy.__version__,
            "system": "RDKRC2 SinglePendulum (damped, downward regulation)",
            "process_noise": "Additive after LSODA step; physical std = sigma*[pi,8]",
            "state_lift": "Frozen deterministic encoder mean, periodic angle input",
            "input_constraint": "Physical clipping to [-8,8] before residual update",
            "horizon": HORIZON, "dt": .02, "sigmas": SIGMAS, "eta": ETA,
            "alpha_grid": ALPHAS, "seeds": SEEDS,
            "success": "Mean of theta^2+velocity^2 over final 20 states <= 0.01",
            "cost": "sum x' diag(5,.01) x + .1 u^2 plus terminal state penalty",
            "training_config": study.cfg})
        study.prepare()
    else:
        study.load_head()
        if args.stage == "select":
            study.select(args.trials or 20)
        else:
            study.final(args.trials or 100)


if __name__ == "__main__":
    main()
