"""Summarize and verify the paired rollout shards used in the report."""

import argparse
import csv
from collections import defaultdict
from itertools import product
import json
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

from run_benchmark import (
    FULL, NOMINAL, NOISE_SEED, PHYS, QUADRATIC, SHIFT, TRAIN_SIGMA,
    experiment_grid, write_json,
)
from run_closed_loop import coordinate_maps, initial_state, pendulum_step, wrap_angle


def write_csv(path, rows):
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def add_episode_statistics(summary, episodes, fields):
    for field in fields:
        values = np.asarray([row[field] for row in episodes if row[field] is not None])
        summary[field + "_mean"] = float(values.mean()) if len(values) else None
        summary[field + "_std"] = float(values.std(ddof=1)) if len(values) > 1 else None
        summary[field + "_max"] = float(values.max()) if len(values) else None


def add_step_statistics(summary, data, signal, stats):
    values = np.concatenate([x[signal].ravel() for x in data])
    values = values[np.isfinite(values)]
    for stat in stats:
        if stat == "median":
            val = np.median(values)
        elif stat == "p95":
            val = np.quantile(values, .95)
        else:
            val = getattr(np, stat)(values)
        summary[signal + "_" + stat] = float(val)


def check_trace(row, arrays, slot, refs, targets, replay_errors):
    center, scale, limit = coordinate_maps(row["system"])
    del center
    stop = row["steps"]
    seed = row["seed"]
    task = row["task"]
    states = arrays["states"][slot, :stop+1]
    actions = arrays["actions"][slot, :stop]
    physical = (states - refs[:stop+1]) * scale
    assert np.isfinite(states).all() and np.isfinite(actions).all() and np.all(abs(actions) <= limit)
    np.testing.assert_array_equal(states[0], initial_state(row["system"], seed, refs))
    np.testing.assert_allclose(.1*np.square(actions).sum(), row["input_cost"], rtol=1e-12)
    if task == "pendulum":
        physical[:, 0] = wrap_angle(physical[:, 0])
        q = np.array([5., .01])
        noise = np.random.default_rng(np.random.SeedSequence([NOISE_SEED, seed])).standard_normal((200, 2))
        prediction = pendulum_step(states[:-1], actions / limit) + row["sigma"] * noise[:stop]
        if stop:
            replay_errors.append(float(np.max(np.abs(states[1:]-prediction))))
            np.testing.assert_allclose(states[1:], prediction, rtol=0., atol=1e-12)
            np.testing.assert_allclose(np.sqrt(np.mean(physical[1:,0]**2)), row["angle_rmse"], rtol=1e-12)
        if stop >= 20:
            np.testing.assert_allclose(np.square(physical[-20:]).sum(1).mean(), row["tail"], rtol=1e-12)
        assert row["success"] == (row["completed"] and row["tail"] <= .01)
    else:
        q = np.r_[np.full(10, 10.), np.zeros(4)]
        if stop:
            ee = arrays["ee"][slot, 1:stop+1]
            magnitudes = np.linalg.norm(ee-targets[1:stop+1], axis=1)
            np.testing.assert_allclose([np.sqrt(np.mean(magnitudes**2)), magnitudes.max()],
                                       [row["rmse_m"], row["max_error_m"]], rtol=1e-12)
    calculated_cost = float((np.square(physical[:-1])*q).sum()) + row["input_cost"]
    np.testing.assert_allclose(calculated_cost, row["total_cost"], rtol=1e-12)


def compare_zero_noise(output, gate_dir, episodes, paths):
    gate = json.loads((gate_dir / "episodes.json").read_text())
    selected = [r for r in gate if r["method"] in ("Manifold-DARE-LQT", PHYS) and r["horizon"] != 1]
    old_masks = {"Manifold-DARE-LQT": NOMINAL, PHYS: PHYS}
    observed = {(r["system"],r["mode"],r["seed"],r["variant"]): r for r in episodes
                if r["sigma"] == 0. and r["task"] != "star"}
    deviations = defaultdict(float)
    with np.load(gate_dir / "traces.npz") as saved:
        for r in selected:
            variant = old_masks[r["method"]]
            new = observed[(r["system"], r["mode"], r["seed"], variant)]
            np.testing.assert_allclose(new["input_cost"], r["input_cost"], rtol=1e-10)
            key = f"{r['system']}__{r['mode']}__{r['method']}__H{r['horizon']}__{r['seed']}"
            path_key = (new["task"], r["mode"], 0., variant, "closed_loop", r["seed"])
            path, slot = paths[path_key]
            with np.load(path) as f:
                for field in ("states", "actions"):
                    error = float(np.max(np.abs(saved[key+"__"+field] - f[field][slot])))
                    name = r["system"] + "_max_" + field + "_difference"
                    deviations[name] = max(deviations[name], error)
    assert len(selected) == 44 and max(deviations.values()) < 1e-9
    return {"episodes_checked": len(selected), **deviations}


class PairedStatistics:
    def __init__(self):
        rng = np.random.default_rng(2026120301)
        self.signs = {
            100: rng.choice(np.array([-1., 1.]), size=(65536, 100)),
            5: np.asarray(list(product((-1., 1.), repeat=5))),
        }
        self.resamples = {n: rng.integers(n, size=(10000, n)) for n in self.signs}

    def compare(self, left, right, win_high=False):
        valid = [(a,b) for a,b in zip(left,right) if a is not None and b is not None]
        assert len(valid) == len(left) == len(right), "Paired inference requires complete matched metrics"
        a, b = np.asarray(valid).T.astype(float)
        diffs = a - b
        n = len(diffs)
        tolerance = np.isclose(a, b, rtol=1e-10, atol=1e-12)
        wins = int(np.sum((diffs > 0 if win_high else diffs < 0) & ~tolerance))
        losses = int(np.sum(~tolerance)) - wins
        low, high = np.quantile(diffs[self.resamples[n]].mean(1), [.025, .975])
        if win_high:
            p = binomtest(wins, wins+losses, .5).pvalue if wins+losses else 1.
            test = "exact McNemar"
        else:
            observed = abs(diffs.sum())
            statistic = np.abs(self.signs[n] @ diffs)
            epsilon = 32 * np.finfo(float).eps * np.abs(diffs).sum()
            extremes = np.count_nonzero(statistic >= observed-epsilon)
            p = extremes/len(statistic) if n == 5 else (extremes+1)/(len(statistic)+1)
            test = "exact sign flip" if n == 5 else "65536 Monte Carlo sign flips"
        mean = float(diffs.mean())
        base = float(b.mean())
        return dict(n=n, test=test, mean=mean, std=float(diffs.std(ddof=1)),
                    ci95_low=float(low), ci95_high=float(high), win=wins, tie=n-wins-losses, loss=losses,
                    relative_to_baseline_pct=(100*mean/base if abs(base) > 1e-15 else None),
                    p_raw=float(p))


def paired_tests(episode_groups):
    paired = PairedStatistics()
    rows = []
    groups = sorted({key[:3] for key in episode_groups})
    for task, mode, sigma in groups:
        block = (task, mode, sigma)
        keys = [(v, "closed_loop", b, "closed_loop") for v in (QUADRATIC, FULL) for b in (PHYS, NOMINAL)]
        if (*block, SHIFT, "closed_loop") in episode_groups:
            keys.append((SHIFT, "closed_loop", FULL, "closed_loop"))
        if (*block, FULL, "open_loop") in episode_groups:
            keys.append((FULL, "open_loop", FULL, "closed_loop"))
        fields = ("success", "tail", "total_cost") if task == "pendulum" else ("rmse_m", "total_cost")
        for a, a_rollout, b, b_rollout in keys:
            trials_a = sorted(episode_groups[(*block, a, a_rollout)], key=lambda x: x["seed"])
            trials_b = sorted(episode_groups[(*block, b, b_rollout)], key=lambda x: x["seed"])
            assert [r["seed"] for r in trials_a] == [r["seed"] for r in trials_b]
            assert all(r["completed"] for r in trials_a+trials_b)
            for field in fields:
                stats = paired.compare([r[field] for r in trials_a], [r[field] for r in trials_b], field == "success")
                rows.append(dict(task=task, mode=mode, sigma=sigma, variant=a, rollout=a_rollout, baseline=b,
                                 baseline_rollout=b_rollout, metric=field, **stats))
    pools = ([r for r in rows if r["task"] == "pendulum"], [r for r in rows if r["task"] != "pendulum"])
    for pool in pools:
        adjusted = 0.
        for rank, row in enumerate(sorted(pool, key=lambda r: r["p_raw"])):
            adjusted = min(1., max(adjusted, row["p_raw"] * (len(pool)-rank)))
            row["p_holm"] = adjusted
    return rows


def analyze(output, gate_dir, prior):
    tables = output / "tables"
    tables.mkdir(exist_ok=True)
    config = json.loads((output / "config.json").read_text())
    jobs = experiment_grid(config["franka_sigma003"])
    cfg_seeds = {"pendulum": config["pendulum_seeds"], "eight": config["franka_seeds"], "star": config["franka_seeds"]}
    with np.load(prior / "references.npz") as f:
        reference = {task: (f[task+"_references"],f[task+"_targets"]) for task in ("eight","star")}
    reference["pendulum"] = (np.zeros((201, 2)), None)
    episodes, paths, replay_errors = [], {}, []
    episode_groups, groups = defaultdict(list), defaultdict(list)
    for job in jobs:
        shard = output / "shards" / job.stem
        saved = json.loads(Path(str(shard)+".json").read_text())["episodes"]
        path = Path(str(shard)+".npz")
        with np.load(path) as f:
            arrays = {k:f[k] for k in f.files}
        assert [r["seed"] for r in saved] == list(job.seeds) == arrays["seeds"].tolist()
        block = job.task, job.mode, job.sigma, job.variant, job.rollout
        for slot, row in enumerate(saved):
            assert tuple(row[k] for k in ("task","mode","sigma","variant","rollout")) == block
            check_trace(row, arrays, slot, *reference[job.task], replay_errors)
            paths[(*block, row["seed"])] = (path, slot)
        episodes.extend(saved)
        episode_groups[block].extend(saved)
        if job.variant != PHYS:
            assert np.isfinite(arrays["rho_R"][np.arange(arrays["rho_R"].shape[1])[None] < np.asarray([r["steps"] for r in saved])[:,None]]).all()
        keep = {k: arrays[k] for k in ("cov_trace","adj_trace","rho_R","rho_q","timing_ms") if k in arrays}
        if "nominal_actions" in arrays:
            delta = np.linalg.norm(arrays["actions"]-arrays["nominal_actions"], axis=-1)
            base = np.linalg.norm(arrays["nominal_actions"], axis=-1)
            keep.update(delta_u=delta, relative_delta_u_pct=100*delta/np.maximum(base,1e-6),
                        baseline_below_floor=base < 1e-6, same_action=delta == 0.)
        groups[block].append(keep)

    assert len(episodes) == len(paths) == config["expected_episodes"]
    summary, diagnostics = [], []
    for key, members in episode_groups.items():
        task, mode, sigma, variant, rollout = key
        assert sorted(row["seed"] for row in members) == cfg_seeds[task]
        system = members[0]["system"]
        statistics = dict(task=task, mode=mode, system=system, sigma=sigma, variant=variant,
                          rollout=rollout, episodes=len(members),
                          completed=sum(r["completed"] for r in members))
        wanted = ["input_cost","total_cost","tracking_cost","saturation_rate","state_violation_rate"]
        if system == "pendulum":
            wanted.extend(["tail","angle_rmse"])
            statistics["success_pct"] = 100 * np.mean([r["success"] for r in members])
        else:
            wanted.extend(["rmse_m","max_error_m","start_error_m"])
        add_episode_statistics(statistics, members, wanted)
        timing = [dict(total_ms=a["timing_ms"][...,2]) for a in groups[key]]
        add_step_statistics(statistics, timing, "total_ms", ("mean","median","p95","max"))
        summary.append(statistics)
        if variant == PHYS:
            continue
        row = {k:statistics[k] for k in ("task","mode","system","sigma","variant","rollout","episodes","completed")}
        row["shift_variance"] = sigma**2-TRAIN_SIGMA**2 if variant == SHIFT else 0.
        row["closed_loop_steps"] = sum(r["steps"] for r in members)
        row["horizon_samples"] = row["closed_loop_steps"] * (config["horizon"]-1)
        for field in ("rho_R","rho_q"):
            add_step_statistics(row, groups[key], field, ("median","p95","max"))
        for field in ("cov_trace","adj_trace"):
            add_step_statistics(row, groups[key], field, ("mean","max"))
        if "delta_u" in groups[key][0]:
            for field in ("delta_u","relative_delta_u_pct"):
                add_step_statistics(row, groups[key], field, ("mean","p95","max"))
            for field in ("baseline_below_floor","same_action"):
                add_step_statistics(row, groups[key], field, ("mean",))
        diagnostics.append(row)

    stats = paired_tests(episode_groups)
    from_shards = {(r["task"],r["mode"],r["sigma"],r["variant"],r["rollout"]): r for r in diagnostics}
    ab = [dict(**r, **{k:v for k,v in from_shards[tuple(r[k] for k in ("task","mode","sigma","variant","rollout"))].items()
                       if k not in r}) for r in summary if r["task"] == "pendulum" and r["sigma"] == .005 and r["variant"] == FULL]
    latency = []
    micro = json.loads((output/"microbenchmark.json").read_text())
    for row in micro:
        out = dict(mode=row["mode"], variant=row["variant"], n=300, warmup=20)
        parts = np.asarray(row["timing_ms"])
        for j, name in enumerate(("rollout_jac_ms", "backward_ms", "total_ms")):
            add_step_statistics(out, [{name:parts[:,j]}], name, ("mean","median","p95","max"))
        latency.append(out)
    signals = [r for r in diagnostics if r["sigma"] in (.002,.005) and r["variant"] in (FULL,SHIFT) and r["rollout"] == "closed_loop"]
    artifacts = {
        "episodes": episodes,
        "pendulum": [r for r in summary if r["task"] == "pendulum" and r["rollout"] == "closed_loop"],
        "pendulum_rollout": ab,
        "franka": [r for r in summary if r["task"] != "pendulum"],
        "paired": stats,
        "signals": signals,
        "diagnostics_all": diagnostics,
        "latency": latency,
    }
    for label, rows in artifacts.items():
        write_csv(tables/(label+".csv"), rows)
    anomalies = [r for r in episodes if not r["completed"]]
    status = dict(
        episodes=len(episodes), steps=sum(r["steps"] for r in episodes),
        pendulum_episodes=sum(r["task"] == "pendulum" for r in episodes),
        franka_episodes=sum(r["task"] != "pendulum" for r in episodes),
        paired_settings=len(groups), failures=anomalies,
        pendulum_transition_replay_max=max(replay_errors),
        zero_noise_parity=compare_zero_noise(output, gate_dir, episodes, paths),
        state_limit_crossings_count=sum(r["state_violation_rate"] > 0 for r in episodes),
        episodes_with_saturation=sum(r["saturation_rate"] > 0 for r in episodes),
        max_state_violation_rate=max(r["state_violation_rate"] for r in episodes),
        max_saturation_rate=max(r["saturation_rate"] for r in episodes),
        holm_families=dict(pendulum=sum(r["task"] == "pendulum" for r in stats),
                           franka=sum(r["task"] != "pendulum" for r in stats)),
        raw_significant=sum(r["p_raw"] < .05 for r in stats),
        holm_significant=sum(r["p_holm"] < .05 for r in stats),
    )
    write_json(output/"verification.json", status)
    write_json(output/"summary.json", {k:v for k,v in artifacts.items() if k != "episodes"})
    print(status, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gate", type=Path, required=True)
    parser.add_argument("--prior", type=Path, required=True)
    args = parser.parse_args()
    analyze(args.output, args.gate, args.prior)


if __name__ == "__main__":
    main()

