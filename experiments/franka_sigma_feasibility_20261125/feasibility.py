"""Franka paired covariance-weighted residual compensation experiment.

Run on RDKRC2. Frozen checkpoint and gain; only a separate covariance output
layer is calibrated to repeated one-step process-noise innovations.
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
from scipy.linalg import solve_discrete_are
from scipy.stats import spearmanr
import torch
import pybullet as pb

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments"))
import rkvae

MODEL_ROOT = ROOT / "results/e2_franka_e2_wide_norm_sampled_z_sigma001_200ep_cpu"
CHECKPOINT = MODEL_ROOT / "rkvae_train/best_lifted.pt"
SIGMA = .005
HORIZON = 3000
ETA = .01
GAIN = 10.
ALPHAS = [.1, 1., 10.]
METHODS = {"none": ("fixed", 0.), "fixed_eta001": ("fixed", .01),
           "fixed_eta0002": ("fixed", .002), "fixed_eta005": ("fixed", .05),
           "static": ("static", ETA), "innovation": ("innovation", ETA)}
SEEDS = {"cal_train": 25112521, "cal_validation": 25112522, "cal_test": 25112523,
         "fit": 25112524, "control_validation": 2200001, "control_test": 10001}


def write_json(path, value):
    path = Path(path)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class Study:
    def __init__(self, output):
        self.out = Path(output)
        self.out.mkdir(parents=True, exist_ok=True)
        torch.set_num_threads(1)
        torch.manual_seed(SEEDS["fit"])
        saved = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)
        self.cfg, self.epoch = saved["config"], saved["epoch"]
        self.net = rkvae.make_net(self.cfg, "cpu")
        self.net.load_state_dict(saved["model"])
        self.net.eval()
        for p in self.net.parameters():
            p.requires_grad_(False)
        self.system = rkvae.System("franka")
        self.system.scale = np.asarray(self.cfg["scale"])
        self.system.center = np.asarray(self.cfg["center"])
        self.n, self.m = self.system.n, self.system.m
        self.A, self.B = self.net.lA.weight.detach().numpy(), self.net.lB.weight.detach().numpy()
        self.h = len(self.A)
        self.Binv = np.linalg.pinv(self.B)
        self.Q, self.R, qm, rm, self.input_scale = rkvae.normalized_cost_matrices(self.system, self.cfg, "lifted", .1)
        qz = np.zeros_like(self.A)
        qz[:self.n, :self.n] = qm
        self.P = solve_discrete_are(self.A, self.B, qz, rm)
        self.K = -np.linalg.solve(rm + self.B.T @ self.P @ self.B, self.B.T @ self.P @ self.A)
        self.head = copy.deepcopy(self.net.fc_logvar)
        for p in self.head.parameters():
            p.requires_grad_(True)
        self.base_state = pb.saveState(physicsClientId=self.system.env.client)
        self.reference_cache = {}

    def reset_simulation(self):
        pb.restoreState(self.base_state, physicsClientId=self.system.env.client)

    def encode(self, x, extra=False):
        xt = torch.as_tensor(self.system.norm(np.asarray(x)), dtype=torch.float64)
        with torch.no_grad():
            features = self.net.activation(self.net.encode_feature(xt))
            mu = self.net.fc_mu(features)
            raw = self.net.fc_logvar(features).clamp(-20, 10).exp()
            gx = .1 + .9 * torch.sigmoid(self.net.gx(features))
            z = torch.cat([xt, mu], dim=-1)
        if extra:
            return z.numpy(), gx.numpy(), features.numpy(), raw.numpy()
        return z.numpy(), gx.numpy()

    def reference(self, task, seed):
        key = (task, seed)
        if key not in self.reference_cache:
            self.reset_simulation()
            rng = np.random.default_rng(seed)
            x = self.system.reset(rng)
            reference, target = rkvae.franka_reference(self.system, x, HORIZON, task)
            # Match the original evaluator's vector arithmetic exactly. The
            # high-gain velocity loop amplifies tiny BLAS rounding differences.
            lifted_ref = np.asarray([self.encode(ref)[0] for ref in reference])
            self.reference_cache[key] = (reference, target, lifted_ref)
        return self.reference_cache[key]

    def make_calibration(self, size, seed):
        rng = np.random.default_rng(seed)
        # Half broad states, half states near a reference path fixed before any
        # controller selection. Both tasks contribute geometry, no test rollouts.
        broad = self.system.center + rng.uniform(-.5, .5, (size, self.n))
        for task, offset in [("eight", 0), ("star", size // 4)]:
            reference, _, _ = self.reference(task, 2300001)
            ids = rng.integers(0, len(reference), size // 4)
            broad[offset:offset+size//4] = reference[ids] + rng.normal(size=(size//4, self.n)) * np.r_[np.full(7, .04), np.full(7, .1)]
        broad[:, :7] = np.clip(broad[:, :7], self.system.env.joint_low + .02, self.system.env.joint_high - .02)
        inputs = rng.uniform(-.3, .3, (size, self.m))
        means = []
        for x, u in zip(broad, inputs):
            self.reset_simulation()
            self.system.set(x)
            self.system.env.step(u)
            means.append(self.system.state())
        means = np.asarray(means)
        repeated = means[:, None] + SIGMA * self.system.scale * rng.standard_normal((size, 128, self.n))
        # Bound peak memory when evaluating the shared encoder.
        flat = repeated.reshape(-1, self.n)
        znext = np.concatenate([self.encode(flat[i:i+4096])[0] for i in range(0, len(flat), 4096)]).reshape(size, 128, self.h)
        innovation = znext - znext.mean(axis=1, keepdims=True)
        z, gx, features, raw = self.encode(broad, extra=True)
        return {"states": broad, "inputs": inputs, "features": features,
                "rawvar": raw, "empirical_var": innovation.var(axis=1, ddof=1),
                "innovation": innovation, "gx": gx, "z": z}

    def variance(self, method, feature, sigma=SIGMA):
        if method == "fixed":
            return np.zeros(np.shape(feature)[:-1] + (self.h,))
        if method == "static":
            latent = np.broadcast_to(self.unit_mean, np.shape(feature)[:-1] + (self.h-self.n,))
        else:
            with torch.no_grad():
                latent = self.head(torch.as_tensor(feature)).clamp(-25, 12).exp().numpy()
        return sigma ** 2 * np.concatenate([np.ones(np.shape(feature)[:-1] + (self.n,)), latent], axis=-1)

    def prepare(self):
        started = time.time()
        # Baseline parity before calibration also measures actual runtime.
        self.d_ref = 1.
        parity = self.rollout("fixed", "eight", 2, ETA, 0., save=self.out / "baseline_parity.npz")
        canonical = self.out / "canonical_parity"
        if not (canonical / "metrics.json").exists():
            with (self.out / "canonical_parity.log").open("w") as log:
                subprocess.run([sys.executable, str(ROOT / "experiments/rkvae.py"), "evaluate",
                    "--checkpoint", str(CHECKPOINT), "--mode", "lifted", "--controller", "rkvae",
                    "--eta", str(ETA), "--task", "eight", "--gain-scale", str(GAIN),
                    "--control-r", ".1", "--trials", "1", "--horizon", str(HORIZON),
                    "--seed", "2", "--sigma", str(SIGMA), "--threads", "1",
                    "--output", str(canonical)], stdout=log, stderr=subprocess.STDOUT, check=True)
        old, new = np.load(canonical / "trial_000.npz"), np.load(self.out / "baseline_parity.npz")
        # Historical code stored a pre-reference random state at states[0].
        checks = {"max_state_difference_after_step1": float(np.max(abs(old["states"][1:] - new["states"][1:]))),
                  "max_control_difference": float(np.max(abs(old["controls"] - new["controls"]))),
                  "max_reference_difference": float(np.max(abs(old["references"] - new["references"]))),
                  "same_noise": bool(np.array_equal(old["noise"], new["noise"])),
                  "rollout_wall_seconds": parity["wall_seconds"], "metrics": parity,
                  "comparison": "Original evaluator rerun in the same numerical environment"}
        write_json(self.out / "baseline_parity.json", checks)
        assert checks["same_noise"] and checks["max_state_difference_after_step1"] < 1e-6, checks
        data = {}
        for name, count in [("train", 768), ("validation", 192), ("test", 256)]:
            data[name] = self.make_calibration(count, SEEDS["cal_" + name])
            np.savez_compressed(self.out / f"calibration_{name}.npz", **data[name])
        train, val = data["train"], data["validation"]
        target = train["empirical_var"][:, self.n:] / SIGMA**2
        validation_target = val["empirical_var"][:, self.n:] / SIGMA**2
        self.unit_mean = target.mean(axis=0)
        self.raw_scale = self.unit_mean / train["rawvar"].mean(axis=0)
        self.d_ref = SIGMA**2 * np.r_[np.ones(self.n), self.unit_mean].mean()
        x, xv = torch.from_numpy(train["features"]), torch.from_numpy(val["features"])
        y, yv = torch.from_numpy(target).clamp_min(1e-12), torch.from_numpy(validation_target).clamp_min(1e-12)
        with torch.no_grad():
            self.head.weight.zero_()
            self.head.bias.copy_(torch.log(torch.from_numpy(self.unit_mean).clamp_min(1e-12)))
        opt = torch.optim.Adam(self.head.parameters(), lr=.015)
        history, best = [], float("inf")
        for epoch in range(1501):
            lv = self.head(x).clamp(-25, 12)
            loss = .5 * (lv + y * (-lv).exp()).mean()
            opt.zero_grad(); loss.backward(); opt.step()
            if epoch % 20 == 0:
                with torch.no_grad():
                    lvv = self.head(xv).clamp(-25, 12)
                    score = float(.5 * (lvv + yv * (-lvv).exp()).mean())
                history.append({"epoch": epoch, "train": float(loss), "validation": score})
                if score < best:
                    best, best_epoch, best_state = score, epoch, copy.deepcopy(self.head.state_dict())
        self.head.load_state_dict(best_state)
        self.head.eval()
        torch.save({"head": best_state, "unit_mean": self.unit_mean, "raw_scale": self.raw_scale,
                    "d_ref": self.d_ref, "best_epoch": best_epoch, "history": history}, self.out / "innovation_head.pt")
        reports = {name: self.calibration_report(d) for name, d in data.items()}
        write_json(self.out / "calibration_metrics.json", {"reports": reports, "best_epoch": best_epoch,
                   "sigma": SIGMA, "d_ref": self.d_ref, "elapsed_seconds": time.time()-started})
        print(json.dumps({"stage": "prepare", "parity": checks, "calibration_test": reports["test"]}), flush=True)

    def load_head(self):
        d = torch.load(self.out / "innovation_head.pt", map_location="cpu", weights_only=False)
        self.head.load_state_dict(d["head"])
        self.head.eval()
        self.unit_mean, self.raw_scale, self.d_ref = d["unit_mean"], d["raw_scale"], d["d_ref"]

    def calibration_report(self, data):
        actual = data["empirical_var"][:, self.n:]
        predictions = {"raw_vae": data["rawvar"], "scaled_vae": data["rawvar"] * self.raw_scale * SIGMA**2,
                       "static": self.variance("static", data["features"])[:, self.n:],
                       "innovation": self.variance("innovation", data["features"])[:, self.n:]}
        report = {}
        for name, predicted in predictions.items():
            ratio = np.maximum(predicted, 1e-15)/np.maximum(actual, 1e-15)
            correlations = [float(spearmanr(predicted[:, j], actual[:, j]).statistic) for j in range(actual.shape[1]) if np.std(predicted[:, j]) > 1e-15]
            report[name] = {"predicted_mean": float(predicted.mean()), "observed_mean": float(actual.mean()),
                            "log_variance_rmse": float(np.sqrt(np.mean(np.log(ratio)**2))),
                            "median_ratio": float(np.median(ratio)),
                            "coordinate_spearman_median": float(np.median(correlations)) if correlations else None,
                            "fraction_underpredicted": float(np.mean(ratio < 1))}
        return report

    def rollout(self, method, task, seed, eta, alpha, save=None, sigma=SIGMA):
        reference, target, lifted_ref = self.reference(task, seed)
        self.reset_simulation()
        rng = np.random.default_rng(seed)
        self.system.reset(rng)  # Consume the same initial draw as canonical code.
        x = self.system.set(reference[0])
        states, controls, noise, residuals, corrections, weights, timings, ee = [x.copy()], [], [], [], [], [], [], []
        residual, previous_weight = np.zeros(self.h), np.ones(self.h)
        failure, cost = None, 0.
        start_wall = time.time()
        for k in range(HORIZON):
            ee.append(self.system.env.get_state()[:3])
            start = time.perf_counter()
            z, gx, feature, raw = self.encode(x, extra=True)
            correction = -eta * self.Binv @ (previous_weight * residual)
            xi = GAIN * (self.K @ (z - lifted_ref[min(k+1, HORIZON-1)])) + correction
            u = np.clip(self.input_scale * (xi/gx), -self.system.limit, self.system.limit)
            applied_xi = u/self.input_scale * gx
            variance = self.variance(method, feature, sigma)
            weight = 1. / (1. + alpha/self.d_ref * variance)
            timings.append(time.perf_counter() - start)
            xn, v = self.system.step(u, sigma, rng)
            zn = self.encode(xn)[0]
            new_residual = zn - (self.A @ z + self.B @ applied_xi)
            error = x - reference[k]
            cost += float(error @ self.Q @ error + u @ self.R @ u)
            states.append(xn.copy()); controls.append(u.copy()); noise.append(v.copy())
            residuals.append(new_residual.copy()); corrections.append(correction.copy()); weights.append(previous_weight.copy())
            residual, previous_weight, x = new_residual, weight, xn
            if not np.isfinite(x).all() or np.linalg.norm(x) > 1e4:
                failure = "nonfinite_or_state_norm_gt_1e4"
                break
        completed = len(controls) == HORIZON and failure is None
        if completed:
            error = x - reference[HORIZON-1]
            cost += float(error @ self.Q @ error)
        states, controls, ee = np.asarray(states), np.asarray(controls), np.asarray(ee)
        distance = np.linalg.norm(ee-target[:len(ee)], axis=1)
        tracking = states[:len(ee), :7] - reference[:len(ee), :7]
        row = {"seed": seed, "completed": completed, "failure": failure, "cost": cost,
               "position_rmse_m": float(np.sqrt(np.mean(distance**2))),
               "position_p95_m": float(np.quantile(distance, .95)),
               "position_max_m": float(distance.max()),
               "joint_rmse_rad": float(np.sqrt(np.mean(tracking**2))),
               "input_jitter_rms": float(np.sqrt(np.mean(np.diff(controls, axis=0)**2))),
               "input_energy": float(np.sum(controls**2)),
               "saturation_fraction": float(np.mean(abs(controls) >= .3-1e-10)),
               "correction_rms": float(np.sqrt(np.mean(np.asarray(corrections)**2))),
               "median_controller_ms": float(np.median(timings[10:])*1000),
               "wall_seconds": time.time()-start_wall}
        if save:
            np.savez_compressed(save, states=states, controls=controls, noise=noise, residual=residuals,
                                correction=corrections, weights=weights, ee=ee, targets=target[:len(ee)],
                                references=reference[:len(ee)], controller_time=timings)
        return row

    def group(self, name, method, task, eta, alpha, trials, seed, save=False):
        folder = self.out / name / task
        folder.mkdir(parents=True, exist_ok=True)
        rows = []
        for j in range(trials):
            rows.append(self.rollout(method, task, seed+j, eta, alpha,
                         folder/f"trial_{j:03d}.npz" if save else None))
            print(json.dumps({"group": name, "task": task, "trial": j+1, "trials": trials,
                              "rmse_mm": 1000*rows[-1]["position_rmse_m"], "cost": rows[-1]["cost"],
                              "seconds": rows[-1]["wall_seconds"]}), flush=True)
        result = {"name": name, "method": method, "task": task, "eta": eta, "alpha": alpha,
                  "lambda": alpha/self.d_ref, "sigma": SIGMA, "horizon": HORIZON, "trials": trials,
                  "seed": seed, "completion_percent": 100*float(np.mean([r["completed"] for r in rows])),
                  "rows": rows}
        for key in ["cost", "position_rmse_m", "position_p95_m", "position_max_m", "joint_rmse_rad",
                    "input_jitter_rms", "input_energy", "saturation_fraction", "correction_rms", "median_controller_ms"]:
            result[key+"_mean"] = float(np.mean([r[key] for r in rows]))
            result[key+"_std"] = float(np.std([r[key] for r in rows]))
        write_json(folder/"metrics.json", result)
        return result

    def select(self, trials):
        candidates, selected = [], {}
        for method in ["static", "innovation"]:
            ranking = []
            for alpha in ALPHAS:
                result = self.group(f"validation/{method}_a{alpha:g}", method, "eight", ETA, alpha, trials,
                                    SEEDS["control_validation"])
                r = {k:v for k,v in result.items() if k != "rows"}
                candidates.append(r); ranking.append(r)
            ranked = sorted(ranking, key=lambda r: (-r["completion_percent"], r["position_rmse_m_mean"], r["cost_mean"]))
            selected[method] = ranked[0]["alpha"]
        write_json(self.out/"controller_selection.json", {"selected": selected, "candidates": candidates,
                   "rule": "completion, position RMSE, cost on Eight only; same selection transferred to Star"})

    def test(self, task, trials, methods):
        selected = json.loads((self.out/"controller_selection.json").read_text())["selected"]
        for name in methods:
            method, eta = METHODS[name]
            metrics = self.out/"test"/name/task/"metrics.json"
            if metrics.exists():
                print("EXISTS", metrics, flush=True)
                continue
            self.group("test/"+name, method, task, eta, selected.get(method, 0.), trials,
                       SEEDS["control_test"], save=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["prepare", "select", "test"])
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--task", choices=["eight", "star"], default="eight")
    p.add_argument("--trials", type=int, default=None)
    p.add_argument("--methods", nargs="+", choices=list(METHODS), default=list(METHODS))
    args = p.parse_args()
    study = Study(args.output)
    if args.stage == "prepare":
        sources = ["experiments/rkvae.py", "train/Learn_Kovae_with_KlinearEig.py", "franka/franka_env.py"]
        write_json(args.output/"protocol.json", {"checkpoint": str(CHECKPOINT), "checkpoint_sha256": sha(CHECKPOINT),
            "checkpoint_epoch": study.epoch, "source_sha256": {f:sha(ROOT/f) for f in sources},
            "script_sha256": sha(__file__), "seeds": SEEDS, "eta": ETA, "gain_scale": GAIN,
            "sigma_normalized": SIGMA, "horizon": HORIZON, "dt": .02, "physical_limit": .3,
            "calibration_counts": {"train":768,"validation":192,"test":256}, "repeats":128,
            "calibration": "Fit independent fc_logvar copy to centered repeated next-lift innovations; fixed means/dynamics/gx",
            "selection": "Eight only, 3 independent seeds per alpha; no test adaptation",
            "initialization": "Restore initial PyBullet full state before each rollout; paired reference/initial/noise",
            "metrics": "Pretransition EE position vs prescribed Cartesian path; physical quadratic cost; velocity command jitter",
            "versions": {"torch":torch.__version__,"numpy":np.__version__}, "training_config":study.cfg,
            "git_status_before":subprocess.check_output(["git","status","--short"],cwd=ROOT,text=True)})
        study.prepare()
    else:
        study.load_head()
        if args.stage == "select":
            study.select(args.trials or 3)
        else:
            study.test(args.task, args.trials or 10, args.methods)


if __name__ == "__main__":
    main()
