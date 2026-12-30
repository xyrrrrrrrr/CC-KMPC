"""Reproduce the Franka pilot scores and diagnose free lifted-state rollout."""

import argparse
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

import numpy as np
import torch

from model import ProbKoopmanStage1
from rkvae import System, collect, losses, make_net
from train import MODES, OUT, tensor_data


HORIZON = 10
VARIANTS = ("plain", "damped", "legacy", "deterministic")


def load_representation(mode, variant, states, controls, raw):
    """Load checkpoints where available and reproduce the two unsaved variants."""
    torch.manual_seed(2)
    if variant == "legacy":
        branch = "lifted" if mode == "control-lifted" else mode
        model = make_net(dict(n=14, m=7, latent=20, input_scale=[0.3] * 7), "cpu")
        lift = lambda x: torch.cat((x, model.encode_only(x)[0]), dim=-1)
        predict = lambda z, u: model.predict(z, u, branch)
    else:
        model = ProbKoopmanStage1(14, 7, mode).double()
        lift, predict = model.lift, model
    checkpoint = OUT / f"franka_{mode}_{variant}.pt"
    if checkpoint.exists():
        model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    else:
        assert variant in ("plain", "legacy"), checkpoint
        optimizer = torch.optim.Adam(model.parameters(), lr=0.002)
        for _ in range(40):
            for ids in torch.randperm(states.shape[1]).split(16):
                if variant == "legacy":
                    loss = losses(model, raw[:, ids], branch)[0]
                else:
                    loss = model.objective(states[:-1, ids], controls[:, ids],
                                           states[1:, ids], lambda_damp=0.0)
                assert loss.isfinite()
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
    model.eval().requires_grad_(False)
    return model, lift, predict


def quantiles(x):
    """Report the median, upper decile, and upper percentile."""
    return np.quantile(np.asarray(x), [0.5, 0.9, 0.99]).tolist()


@torch.no_grad()
def audit_model(mode, variant, model, lift, predict, states, normalized_u, raw, scale, limit):
    n, m = scale.numel(), limit.numel()
    starts = len(states) - HORIZON
    measurements = lift(states)
    all_one_step = predict(measurements[:-1], normalized_u)
    one_step_mse = ((all_one_step[..., :n] - states[1:]) * scale).square().mean().item()
    free = relift = measurements[:starts]
    free_paths, latent_drift, off_graph_terms = [], [], []
    relift_mse, teacher_mse = [], []
    tangent = torch.eye(model.h, dtype=states.dtype) if variant != "legacy" else None
    for i in range(HORIZON):
        u = normalized_u[i:i+starts]
        target = states[i+1:i+1+starts]
        current_projection = lift(free[..., :n])
        next_free = predict(free, u)
        physical_contribution = next_free[..., :n] - predict(current_projection, u)[..., :n]
        off_graph_terms.append((physical_contribution * scale).square().mean().item())
        next_projection = lift(next_free[..., :n])
        latent_drift.append((next_free[..., n:] - next_projection[..., n:]).square().mean().sqrt().item())
        if tangent is not None:
            jac = model.predictor_state_jacobian(free, u)
            drift = free[..., n:] - current_projection[..., n:]
            contribution = (jac[..., :n, n:] @ drift.unsqueeze(-1)).squeeze(-1)
            torch.testing.assert_close(contribution, physical_contribution, atol=1e-11, rtol=1e-10)
            tangent = jac @ tangent
        free = next_free
        free_paths.append(free)
        relift = lift(predict(relift, u)[..., :n])
        relift_mse.append(((relift[..., :n] - target) * scale).square().mean().item())
        teacher = all_one_step[i:i+starts, :, :n]
        teacher_mse.append(((teacher - target) * scale).square().mean().item())
    paths = torch.stack(free_paths)
    truth = torch.stack([states[i:i+starts] for i in range(1, HORIZON+1)])
    error_normalized = paths[..., :n] - truth
    error_physical = scale * error_normalized
    final_error = error_physical[-1]
    mse_by_window = final_error.square().mean(-1)
    total_squared_error = mse_by_window.sum().item()
    worst = np.unravel_index(int(mse_by_window.argmax()), mse_by_window.shape)

    # Recompute one window at a time from unconverted stored controls. This
    # uses explicit scalar time/trajectory indices independently of the slices.
    scalar_paths = torch.empty_like(paths)
    for start, episode in product(range(starts), range(states.shape[1])):
        state = lift(raw[start, episode, m:])
        for step in range(HORIZON):
            action = raw[start+step, episode, :m] / limit
            state = predict(state, action)
            scalar_paths[step, start, episode] = state
    torch.testing.assert_close(paths, scalar_paths, atol=1e-10, rtol=1e-10)
    scalar_diff = (paths - scalar_paths).abs().max().item()

    report = json.loads((OUT / f"franka_{mode}_{variant}.json").read_text())
    free_mse = error_physical.square().mean(dim=(1, 2, 3))
    # The pilot computed the unit conversion from a list with the default
    # float32 dtype; use that conversion when verifying the archived scores.
    old_scale = scale.to(torch.float32)
    original_units = [
        ((all_one_step[..., :n] - states[1:]) * old_scale).square().mean().item(),
        (error_normalized[-1] * old_scale).square().mean().item(),
    ]
    archived_metrics = np.array([report["one"], report["ten"]])
    np.testing.assert_allclose(original_units, archived_metrics, rtol=1e-8, atol=1e-11)
    result = dict(
        checkpoint_source="retrained" if variant in ("plain", "legacy") else "saved",
        original=report,
        archived_mse_reproduction_max_abs_difference=float(np.max(abs(original_units - archived_metrics))),
        one_step_full=one_step_mse,
        mse_free=free_mse.tolist(),
        mse_normalized_free=error_normalized.square().mean(dim=(1, 2, 3)).tolist(),
        mse_relift=relift_mse,
        mse_teacher=teacher_mse,
        mse_position_free=error_physical[..., :7].square().mean(dim=(1, 2, 3)).tolist(),
        mse_velocity_free=error_physical[..., 7:].square().mean(dim=(1, 2, 3)).tolist(),
        latent_off_graph_rmse=latent_drift,
        latent_off_graph_physical_correction_mse=off_graph_terms,
        window_mse_median_p90_p99=quantiles(mse_by_window),
        window_mse_max=mse_by_window.max().item(),
        fraction_of_mse_from_top_5pct=torch.topk(mse_by_window.flatten(), int(mse_by_window.numel()*0.05)).values.sum().item() / total_squared_error,
        fraction_windows_mse_above_1=(mse_by_window > 1).double().mean().item(),
        worst_window_start_and_episode=list(map(int, worst)),
        worst_window_truth_physical_relative_to_center=(truth[-1][worst] * scale).tolist(),
        worst_window_prediction_physical_relative_to_center=(paths[-1][worst][:n] * scale).tolist(),
        validation_velocity_max_abs=(states[..., 7:] * scale[7:]).abs().max().item(),
        predicted_velocity_max_abs=(paths[-1, ..., 7:n] * scale[7:]).abs().max().item(),
        max_batch_scalar_diff=scalar_diff,
    )
    if tangent is not None:
        A = model.transition.weight
        one_step_jac = model.predictor_state_jacobian(measurements[:-1], normalized_u)
        result.update(
            A_spectral_radius=torch.linalg.eigvals(A).abs().max().item(),
            one_step_jac_spectral_radius_quantiles=quantiles(torch.linalg.eigvals(one_step_jac).abs().amax(-1)),
            horizon_jac_physical_gain_quantiles=quantiles(torch.linalg.svdvals(
                tangent[..., :n, :] * scale[:, None])[..., 0]),
        )
    return result


def check_simulator(system, archived):
    """Recreate the collection and evaluate direct replay without future noise."""
    # The original collector shares a simulator across the train and val split.
    collect(system, 128, 24, .002, 2, franka_init_position_width=.35,
            franka_init_velocity_width=.15)
    regenerated = collect(system, 48, 24, .002, 10002, franka_init_position_width=.35,
                          franka_init_velocity_width=.15)
    np.testing.assert_allclose(regenerated, archived, atol=1e-12, rtol=1e-12)
    n, m = system.n, system.m
    states = archived[..., m:] * system.scale + system.center
    actions = archived[..., :m]
    step_sq, horizon_sq = [], []
    noise_free_rng = np.random.default_rng(50299)
    for start, episode in product(range(len(states)-HORIZON), range(states.shape[1])):
        predicted = system.set(states[start, episode])
        for step in range(HORIZON):
            predicted, _ = system.step(actions[start+step, episode], 0.0, noise_free_rng)
            if step == 0:
                step_sq.append(np.square(predicted - states[start+1, episode]).mean())
        horizon_sq.append(np.square(predicted - states[start+HORIZON, episode]).mean())
    return dict(
        regenerated_max_abs_difference=float(np.max(abs(regenerated - archived))),
        no_future_noise_mse_1step_same_windows=float(np.mean(step_sq)),
        no_future_noise_mse_10step=float(np.mean(horizon_sq)),
        n=n,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    states, actions, raw_train = tensor_data("franka", "train", 14, 7)
    val, normalized_u, raw_val = tensor_data("franka", "val", 14, 7)
    system = System("franka")
    try:
        scale = torch.from_numpy(system.scale)
        limit = torch.from_numpy(system.limit)
        torch.testing.assert_close(normalized_u * limit, raw_val[:-1, :, :system.m],
                                   atol=1e-15, rtol=1e-15)
        assert (normalized_u.abs() <= 1).all()
        results = {
            "val_shape": list(raw_val.shape),
            "val_sha256": sha256((OUT / "franka_val.npy").read_bytes()).hexdigest(),
            "train_sha256": sha256((OUT / "franka_train.npy").read_bytes()).hexdigest(),
            "horizon": HORIZON,
            "state_scale": system.scale.tolist(),
            "input_scale": system.limit.tolist(),
            "windows": (len(val) - HORIZON) * val.shape[1],
            "models": {},
        }
        for mode, variant in product(MODES, VARIANTS):
            model, lift, predict = load_representation(mode, variant, states, actions, raw_train)
            results["models"][f"{mode}/{variant}"] = audit_model(
                mode, variant, model, lift, predict, val, normalized_u, raw_val, scale, limit)
            print(f"Reproduced {mode}/{variant}", flush=True)
        results["simulator"] = check_simulator(system, raw_val.numpy())
    finally:
        system.close()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
