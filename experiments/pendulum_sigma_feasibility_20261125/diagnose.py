"""Additional diagnostics on the frozen Pendulum experiment (no tuning)."""
import argparse
import hashlib
from pathlib import Path
import numpy as np
from feasibility import Study, ROOT, SIGMA_REF, SEEDS, write_json, sha


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output", required=True, type=Path)
    args = p.parse_args()
    study = Study(args.output)
    study.load_head()
    anchor = dict(np.load(args.output / "calibration_test.npz"))
    states, inputs = anchor["states"], anchor["inputs"]
    means = []
    for x, u in zip(states, inputs):
        study.system.set(x)
        study.system.env.step(u)
        means.append(study.system.state())
    means = np.asarray(means)
    noise_rng = np.random.default_rng(25112511)
    noise_unit = noise_rng.standard_normal((len(states), 256, 2))
    reports = []
    for sigma in [.005, .02]:
        noisy_next = means[:, None] + sigma * study.system.scale * noise_unit
        znext = study.encode(noisy_next.reshape(-1, 2))[0].reshape(len(states), 256, study.h)
        true_var = znext.var(axis=1, ddof=1)
        pred = study.variance("innovation", anchor["features"], anchor["rawvar"], sigma)
        ratio = pred[:, 2:] / np.maximum(true_var[:, 2:], 1e-15)
        reports.append({"sigma": sigma,
                        "predicted_latent_mean_variance": float(pred[:, 2:].mean()),
                        "observed_latent_mean_variance": float(true_var[:, 2:].mean()),
                        "log_variance_rmse": float(np.sqrt(np.mean(np.log(ratio)**2))),
                        "median_variance_ratio": float(np.median(ratio)),
                        "fraction_variance_underpredicted": float(np.mean(ratio < 1))})
    write_json(args.output / "variance_noise_scaling.json", reports)

    # The same anchor samples used for evaluation are never used to refit weights.
    directions = np.sum(study.Binv**2, axis=0)
    mean_var = anchor["empirical_var"].mean(axis=0)
    contribution = directions * mean_var
    probe = {"zero_lift_norm": float(np.linalg.norm(study.zref)),
             "learned_zero_input_equilibrium_offset_norm": float(np.linalg.norm(study.A @ study.zref - study.zref)),
             "diagonal_projected_noise_physical_fraction": float(contribution[:2].sum()/contribution.sum()),
             "diagonal_projected_noise_latent_fraction": float(contribution[2:].sum()/contribution.sum()),
             "pseudoinverse_squared_norm_by_coordinate": directions.tolist(),
             "diagonal_noise_contribution_by_coordinate": contribution.tolist()}
    write_json(args.output / "compensation_diagnostics.json", probe)

    # Compare innovation weighting with static weighting and smaller eta on the
    # same finished trajectories; no controller changes follow these comparisons.
    import json
    rng = np.random.default_rng(25112512)
    comparisons = []
    for sigma in [.005, .02]:
        suffix = "sigma" + str(sigma).replace(".", "p")
        dynamic = json.loads((args.output / "test/innovation" / suffix / "metrics.json").read_text())
        for baseline in ["static", "vae", "fixed_eta001", "none"]:
            base = json.loads((args.output / "test" / baseline / suffix / "metrics.json").read_text())
            row = {"sigma": sigma, "method": "innovation", "baseline": baseline}
            for key in ["cost", "tail_m", "tail_input_diff_rms", "success"]:
                diff = np.array([float(r[key]) for r in dynamic["rows"]]) - np.array([float(r[key]) for r in base["rows"]])
                means = diff[rng.integers(0, len(diff), (2000, len(diff)))].mean(axis=1)
                row[key] = {"difference": float(diff.mean()), "paired_95pct": np.quantile(means, [.025, .975]).tolist()}
            comparisons.append(row)
    write_json(args.output / "additional_paired_comparisons.json", comparisons)
    protocol = json.loads((args.output / "protocol.json").read_text())
    write_json(args.output / "source_integrity.json", {
        "original_sources_unchanged": all(sha(ROOT / path) == checksum for path, checksum in protocol["source_sha256"].items()),
        "checkpoint_unchanged": sha(protocol["checkpoint"]) == protocol["checkpoint_sha256"],
        "final_experiment_script_sha256": sha(Path(__file__).with_name("feasibility.py")),
        "initial_experiment_script_sha256": protocol["script_sha256"],
    })
    print(json.dumps({"variance_scaling": reports, "compensation": probe}, indent=2), flush=True)


if __name__ == "__main__":
    main()
