"""Audit the legacy RKVAE controller at the Step 0 reference using saved evaluations."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch
from scipy.linalg import solve_discrete_are

from rkvae import System, make_net, normalized_cost_matrices, passive_capture, tracking_error, wrap_angle
from run_closed_loop import Panda, load_references, spectral_radius
from run_manifold import write_json

PENDULUM_RUN = Path("results/e2_pendulum_norm_sampled_z_sigma002_theta2_eta001_200ep_gpu")
FRANKA_RUN = Path("results/e2_franka_e2_wide_norm_sampled_z_sigma001_200ep_cpu/evaluation_gain10_eta001_10trials")
EVALUATIONS = (
    PENDULUM_RUN / "control_bilinear_sigma0/metrics.json",
    PENDULUM_RUN / "control_lifted_sigma0/metrics.json",
    FRANKA_RUN / "rkvae_bilinear_rerun_sigma0/metrics.json",
    FRANKA_RUN / "rkvae_lifted_sigma0/metrics.json",
)
MS_STUDY = Path("results/pendulum_sigma_feasibility_20261125/test_summary.json")


@torch.no_grad()
def audit(evaluation, pendulum, panda, franka_reference):
    data = json.loads(evaluation.read_text())
    ev = data["config"]
    assert ev.get("controller", "rkvae") == "rkvae" and ev["sigma"] == 0.
    path = Path(ev["checkpoint"])
    saved = torch.load(path, map_location="cpu", weights_only=False)
    cfg = saved["config"]
    net = make_net(cfg, "cpu").eval()
    net.load_state_dict(saved["model"])
    damping = cfg["system"] == "damping"
    system = pendulum if damping else panda.system
    x_ref = np.zeros(system.n) if damping else franka_reference
    n, m = system.n, system.m
    system.scale, system.center = np.asarray(cfg["scale"]), np.asarray(cfg["center"])
    mode, eta, alpha = ev["mode"], ev["eta"], ev["gain_scale"]
    assert not passive_capture(system.center, ev.get("lifted_capture_angle"))
    assert cfg.get("normalize_states", True) and cfg.get("normalize_inputs", True)
    _, _, qn, r, input_scale = normalized_cost_matrices(system, cfg, mode, ev["control_r"])
    A = net.lA.weight.numpy()
    h = len(A)
    B = net.lB.weight.numpy()
    B0 = net.lB0.weight.numpy()
    blocks = net.lBbilinear.weight.numpy().reshape(h, m, h)
    q = np.zeros_like(A)
    q[:n, :n] = qn

    def lift(x):
        physical = x * system.scale + system.center
        if damping and ev.get("angle_coordinates") == "periodic":
            physical = tracking_error(physical, np.zeros(n), "damping")
        state = system.norm(physical)
        mu, _, gain = net.encode_only(torch.from_numpy(state))
        return np.r_[state, mu.numpy()], gain.numpy()

    z_ref, _ = lift(x_ref)
    g_ref = B if mode == "lifted" else B0 + blocks @ z_ref
    p_ref = solve_discrete_are(A, g_ref, q, r)
    k_ref = -np.linalg.solve(r + g_ref.T @ p_ref @ g_ref, g_ref.T @ p_ref @ A)

    def plant(state, u_physical):
        if damping:
            system.set(state * system.scale + system.center)
        else:
            panda.restart(state)
        x_next, _ = system.step(u_physical, 0., np.random.default_rng(0))
        return system.norm(x_next)

    def closed(xr):
        x, residual = xr[:n], xr[n:]
        z, g = lift(x)
        if mode == "lifted":
            G, K = B, k_ref
        else:
            G = B0 + blocks @ z
            P = solve_discrete_are(A, G, q, r)
            K = -np.linalg.solve(r + G.T @ P @ G, G.T @ P @ A)
        xi = alpha * K @ (z - z_ref) - eta * np.linalg.pinv(G) @ residual
        gain = g if mode == "lifted" else np.ones(m)
        u = np.clip(input_scale * xi / gain, -system.limit, system.limit)
        x_next = plant(x, u)
        z_next, _ = lift(x_next)
        r_next = z_next - (A @ z + G @ (u / input_scale * gain))
        if damping:
            r_next[0] = wrap_angle(r_next[0] * system.scale[0]) / system.scale[0]
        return np.r_[x_next, r_next]

    ref_extended = np.r_[x_ref, np.zeros(h)]

    def derivative(func, anchor, step):
        return np.column_stack([
            (func(anchor + d) - func(anchor - d)) / (2 * step) for d in step * np.eye(len(anchor))
        ])

    J = derivative(closed, ref_extended, 1e-5)
    steps = (2e-5, 5e-6, 2e-6, 1e-6)
    repeats = [(step, derivative(closed, ref_extended, step)) for step in steps]
    J_2 = repeats[0][1]
    open_A = derivative(lambda x: plant(x, np.zeros(m)), x_ref, 1e-5)
    defect = closed(ref_extended) - ref_extended
    trials = data["trials"]
    row = dict(
        system=cfg["system"], mode=mode, evaluation=str(evaluation), weights=str(path),
        weights_sha256=sha256(path.read_bytes()).hexdigest(), epoch=saved.get("epoch"),
        n=n, m=m, h=h, alpha=alpha, eta=eta, qn_diag=np.diag(qn), r_diag=np.diag(r),
        sequence=cfg["sequence"], variant=cfg["variant"], b0_floor=cfg.get("b0_floor", 0.),
        b0_floor_weight=cfg.get("b0_floor_weight", 0.), rho_A=spectral_radius(A),
        trace_P=float(p_ref.trace()), rho_lifted_dare=spectral_radius(A + g_ref @ k_ref),
        rho_sim=spectral_radius(J[:n, :n]), rho_sim_with_residual=spectral_radius(J),
        rho_plant_open=spectral_radius(open_A),
        ref_norm=x_ref, fd_step=1e-5, fd_repeat_max=float(np.max(np.abs(J - J_2))),
        fd_sensitivity=[
            dict(step=step, rho_sim=spectral_radius(j[:n, :n]),
                 rho_sim_with_residual=spectral_radius(j),
                 diff_vs_base_max=float(np.max(np.abs(j - J))))
            for step, j in repeats
        ],
        physical_ref_drift_norm=float(np.linalg.norm(defect[:n])),
        residual_ref_drift_norm=float(np.linalg.norm(defect[n:])),
        saved_trials=len(trials),
        saved_angle_success_count=sum(r.get("success") is True for r in trials) if damping else None,
        saved_ee_rmse_m=None if damping else float(np.mean([r["position_rmse_m"] for r in trials])),
    )
    print(f"{row['system']} {mode}: epoch={row['epoch']} h={h} rho_A={row['rho_A']:.9f} "
          f"trace_P={row['trace_P']:.9f} rho_sim={row['rho_sim']:.9f} "
          f"rho_aug={row['rho_sim_with_residual']:.9f}", flush=True)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prior", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    args.output.mkdir(parents=True, exist_ok=True)
    pendulum, panda = System("damping"), Panda()
    try:
        refs = load_references(args.prior, panda)
        reference = np.concatenate([ref for ref, _, _ in refs.values()]).mean(0)
        rows = [audit(evaluation, pendulum, panda, reference) for evaluation in EVALUATIONS]
        ms = json.loads(MS_STUDY.read_text())
        historical = [r for r in ms if r["sigma"] == 0. and r["tag"] in ("test/none", "test/fixed_eta001")]
        write_json(args.output / "legacy.json", dict(rows=rows, historical_ms_source=str(MS_STUDY),
                                                   historical_ms=historical))
    finally:
        pendulum.close()
        panda.close()


if __name__ == "__main__":
    main()

