"""Validate the run grid and aggregate safety, tracking, paired deltas and latency."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

import numpy as np

from run_benchmark import NOISE_SEED, write_json
from run_cc_kmpc import FRANKA_SEEDS, build_jobs
from run_closed_loop import PENDULUM_SEEDS, coordinate_maps, pendulum_step, wrap_angle
from scenarios import CONST, DET, JAC, KAPPA, LQT, SF, SHIFT

EXPECTED_VARIANTS = (CONST, JAC, SHIFT)


def save_csv(path, rows):
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def statistics(values):
    array = np.asarray(values)
    return dict(mean=float(array.mean()), std=float(array.std(ddof=1)), p95=float(np.quantile(array,.95)),
                maximum=float(array.max()))


def latencies(raw):
    rows = []
    for item in raw:
        timing = np.asarray(item["timing_ms"])
        assert timing.shape == (300,5) and np.isfinite(timing).all() and (timing>=0).all()
        result = dict(mode=item["mode"],variant=item["variant"],count=300,warmup=20)
        for i, field in enumerate(("rollout","assembly","solve","total","embedded_lqt_other")):
            result.update({f"{field}_{k}":v for k,v in statistics(timing[:,i]).items()})
        result["below_5ms_pct"] = float(100*np.mean(timing[:,3] < 5.))
        rows.append(result)
    return rows


def aggregate(key, rows):
    scenario,mode,sigma,variant,kappa = key
    out = dict(scenario=scenario,mode=mode,sigma=sigma,variant=variant,kappa=kappa,n=len(rows),
               steps=sum(r["steps"] for r in rows), episode_violation_pct=100*np.mean([r["episode_violation"] for r in rows]))
    meters = ("rmse","interior_rmse","input_cost","max_violation","step_violation_pct","boundary_violation_pct",
              "slack_activation_pct","first_slack_activation_pct","slack_max","iterations_mean","iterations_max",
              "predicted_face_risk_mean_pct","projected_error_rms_sigma","face_residual_exceeds_kappa_pct",
              "directional_std0_mean","directional_stdH_mean","offdiag_std_relative_change_H_pct",
              "mean_ms","p95_ms","saturation_pct")
    for field in meters:
        values = [r[field] for r in rows if r.get(field) is not None]
        if values:
            out.update({f"{field}_{k}":v for k,v in statistics(values).items()})
    for field in ("qp_failures","qp_solved","qp_almost_solved"):
        out[field] = sum(r[field] for r in rows)
    attempts = out["qp_failures"]+out["qp_solved"]+out["qp_almost_solved"]
    out["qp_fail_pct"] = 100*out["qp_failures"]/attempts if attempts else None
    out["boundary_steps"] = rows[0]["boundary_steps"]
    out["interior_steps"] = rows[0]["interior_steps"]
    return out


class PairedTest:
    def __init__(self, seed=2026120309):
        rng = np.random.default_rng(seed)
        self.flip = {
            10: np.array(list(product((-1.,1.), repeat=10))),
            100: rng.choice([-1.,1.],size=(65536,100)),
        }
        self.bootstrap = {n:rng.integers(n,size=(10000,n)) for n in self.flip}

    def run(self, a, b, sigma):
        diff = np.asarray(a,dtype=float)-np.asarray(b,dtype=float)
        n = len(diff)
        mean, std = diff.mean(), diff.std(ddof=1)
        low, high = np.quantile(diff[self.bootstrap[n]].mean(axis=1),[.025,.975])
        tol = 1e-12
        p = None
        if sigma > 0.:
            result = np.abs(self.flip[n] @ diff)
            hits = np.count_nonzero(result >= np.abs(diff.sum()) - 32*np.finfo(float).eps*np.abs(diff).sum())
            p = float(hits/len(result) if n==10 else (hits+1)/(len(result)+1))
        return dict(n=n, mean=float(mean),std=float(std),ci95_low=float(low),ci95_high=float(high), p=p,
                    win=int((diff < -tol).sum()),tie=int((abs(diff)<=tol).sum()),loss=int((diff > tol).sum()))


def paired(groups):
    comparisons = []
    stats = PairedTest()
    for key,left in groups.items():
        scenario, mode, sigma, controller, kappa = key
        if kappa != KAPPA or controller not in (JAC,SHIFT):
            continue
        baselines = (DET,SF,CONST) if controller==JAC else (JAC,DET,SF,CONST)
        for baseline in baselines:
            right = groups[scenario,mode,sigma,baseline,0. if baseline==DET else KAPPA]
            assert [r["seed"] for r in left] == [r["seed"] for r in right]
            fields = ("step_violation_pct","episode_violation","max_violation","rmse","input_cost")
            if left[0]["boundary_violation_pct"] is not None:
                fields += ("boundary_violation_pct","interior_rmse")
            for field in fields:
                values = stats.run([r[field] for r in left], [r[field] for r in right], sigma)
                comparisons.append(dict(scenario=scenario,mode=mode,sigma=sigma,variant=controller,
                                        baseline=baseline, metric=field,**values))
    for scenario in {r["scenario"] for r in comparisons}:
        pool = sorted((r for r in comparisons if r["scenario"] == scenario and r["p"] is not None),
                      key=lambda r:r["p"])
        previous = 0.
        for i,row in enumerate(pool):
            previous = min(1.,max(previous,(len(pool)-i)*row["p"]))
            row["p_holm"] = previous
    return comparisons


def pareto_points(summary):
    result = []
    for scenario,modes in (("1A",("bilinear","control-lifted")),("eight-2A",("control-lifted",)),
                           ("eight-2B",("control-lifted",))):
        for mode,sigma in product(modes,(.002,.005)):
            group = [r for r in summary if (r["scenario"],r["mode"],r["sigma"])==(scenario,mode,sigma)
                     and (r["variant"]==DET or r["variant"] in EXPECTED_VARIANTS)]
            metric = "step_violation_pct_mean" if scenario=="1A" else "boundary_violation_pct_mean"
            assert len(group) == (9 if sigma==.002 else 13)
            for row in group:
                y, x = row[metric],row["rmse_mean"]
                dominates = [f"{r['variant']} @ {r['kappa']:g}" for r in group
                             if r[metric] <= y and r["rmse_mean"] <= x
                             and (r[metric] < y or r["rmse_mean"] < x)]
                result.append(dict(scenario=scenario,mode=mode,sigma=sigma,kappa=row["kappa"],
                                   variant=row["variant"], safety_metric=metric, violation_pct=y,
                                   episode_violation_pct=row["episode_violation_pct"],
                                   rmse=x, interior_rmse=row["interior_rmse_mean"],
                                   input_cost=row["input_cost_mean"], nondominated=not dominates,
                                   dominated_by="; ".join(dominates)))
    return result


def verify_trace(row, trace, scenario):
    pendulum = row["scenario"] in ("1A","1B")
    center, scale, limit = coordinate_maps("pendulum" if pendulum else "franka")
    states,u = trace["states"],trace["actions"]
    assert len(states) == row["steps"]+1 and len(u)==row["steps"] and (np.abs(u)<=limit).all()
    np.testing.assert_array_equal(states[0],scenario["initial_normalized"])
    np.testing.assert_allclose(.1*np.square(u).sum(),row["input_cost"],rtol=1e-12)
    angle_or_ee_error = trace["errors"]
    np.testing.assert_allclose(np.sqrt(np.mean(angle_or_ee_error**2)),row["rmse"],rtol=1e-12)
    physical = states[1:]*scale+center
    delta = physical @ np.asarray(scenario["physical_Gamma_x"]).T-np.asarray(scenario["physical_gamma_x"])
    np.testing.assert_array_equal(delta,trace["depths"])
    depth = delta.max(axis=1)
    np.testing.assert_allclose(100*np.mean(depth>1e-12),row["step_violation_pct"])
    if pendulum:
        noise = np.random.default_rng(np.random.SeedSequence([NOISE_SEED,row["seed"]])).standard_normal((len(u),len(scale)))*row["sigma"]
        np.testing.assert_allclose(pendulum_step(states[:-1],u/limit)+noise,states[1:],atol=1e-12,rtol=0.)
        np.testing.assert_allclose(np.abs(wrap_angle((states[1:,0]-trace["references"][1:,0])*scale[0])),
                                   angle_or_ee_error,atol=1e-12)
    else:
        np.testing.assert_allclose(np.linalg.norm(trace["ee"][1:]-trace["targets"][1:],axis=1),angle_or_ee_error)
    if row["boundary_steps"]:
        np.testing.assert_allclose(100*np.mean(depth[trace["boundary"]] > 1e-12),row["boundary_violation_pct"])
    np.testing.assert_allclose(100*np.mean(trace["slack"]>1e-6),row["slack_activation_pct"])


def summarize(output):
    config = json.loads((output/"config.json").read_text())
    geometry = json.loads((output/"scenarios.json").read_text())
    execution = json.loads((output/"execution.json").read_text())
    samples, groups = [], defaultdict(list)
    aggregate_groups = []
    paired_noise, expected_noise = {}, {}
    failures = []
    trace_count = 0
    for job in build_jobs():
        scenario = geometry[job.scenario]
        path = output/"shards"/job.path_id
        rows = json.loads(Path(str(path)+".json").read_text())["episodes"]
        assert [r["seed"] for r in rows] == list(job.seeds)
        for row in rows:
            assert tuple(row[k] for k in ("scenario","mode","sigma","variant","kappa")) == job.key
            assert row["steps"] == scenario["steps"]
            assert row["qp_failures"] == len(row["failures"])
            assert row["qp_failures"]+row["qp_solved"]+row["qp_almost_solved"] == (0 if job.variant==LQT else row["steps"])
            noise_key = (job.sigma,row["steps"],row["seed"],job.scenario not in ("1A","1B"))
            previous = paired_noise.setdefault(noise_key,row["noise_sha256"])
            assert row["noise_sha256"] == previous, "Pair did not use common noise"
            if noise_key not in expected_noise:
                n = 14 if noise_key[-1] else 2
                matrix = np.random.default_rng(np.random.SeedSequence([NOISE_SEED,row["seed"]])).standard_normal((row["steps"],n))
                matrix *= job.sigma
                expected_noise[noise_key] = sha256(matrix.tobytes()).hexdigest()
            assert row["noise_sha256"] == expected_noise[noise_key]
            failures.extend(dict(scenario=job.scenario,mode=job.mode,sigma=job.sigma,variant=job.variant,
                                 seed=row["seed"],kappa=job.kappa,**failure) for failure in row["failures"])
            samples.append({k:v for k,v in row.items() if k!="failures"})
        groups[job.key].extend(rows)
        first = PENDULUM_SEEDS[0] if job.scenario in ("1A","1B") else FRANKA_SEEDS[0]
        if first in job.seeds:
            with np.load(Path(str(path)+".npz")) as trace:
                verify_trace(rows[job.seeds.index(first)],trace,scenario)
            trace_count += 1
    for key,rows in groups.items():
        seeds = PENDULUM_SEEDS if key[0] in ("1A","1B") else FRANKA_SEEDS
        assert tuple(r["seed"] for r in rows) == seeds
        aggregate_groups.append(aggregate(key,rows))
    assert trace_count == len(groups)
    assert len(samples) == execution["episodes"] == config["episodes"]
    assert sum(r["steps"] for r in samples) == config["steps"] == execution["steps"]
    paired_results = paired(groups)
    pareto = pareto_points(aggregate_groups)
    latency = latencies(json.loads((output/"microbenchmark.json").read_text()))
    preflight = json.loads((output/"braking_preflight.json").read_text())["rows"]
    primary = [r for r in aggregate_groups if r["kappa"] in (0.,KAPPA)]
    axes = dict(
        episodes=samples,groups=aggregate_groups,pendulum_1A=[r for r in primary if r["scenario"]=="1A"],
        pendulum_1B=[r for r in primary if r["scenario"]=="1B"],
        franka=[r for r in primary if r["scenario"] not in ("1A","1B")],
        pareto=pareto,paired=paired_results,latency=latency,braking_preflight=preflight,
    )
    (output/"tables").mkdir(exist_ok=True)
    for label,rows in axes.items():
        save_csv(output/"tables"/f"{label}.csv",rows)
    validation = dict(
        episodes=len(samples),steps=sum(r["steps"] for r in samples),condition_count=len(groups),
        compared_noise_sequences=len(expected_noise),representative_trajectories_verified=trace_count,
        episode_counts=dict(Counter(r["scenario"] for r in samples)),
        qp_solves=sum(r["qp_solved"] for r in samples),qp_almost_solves=sum(r["qp_almost_solved"] for r in samples),
        qp_failures=len(failures),failure_records=failures,
        max_slack=float(max(r["slack_max"] for r in samples)),
        max_group_slack_pct=float(max(r["slack_activation_pct_mean"] for r in aggregate_groups)),
        max_saturation_pct=float(max(r["saturation_pct"] for r in samples)),
    )
    write_json(output/"verification.json",validation)
    write_json(output/"summary.json",{k:v for k,v in axes.items() if k not in ("episodes","braking_preflight")})
    print(json.dumps({k:v for k,v in validation.items() if k!="failure_records"},indent=2),flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    summarize(parser.parse_args().output)

