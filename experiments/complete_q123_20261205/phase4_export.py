"""Export completed 50-seed tables/figures without changing manuscript claims."""

from collections import defaultdict
from datetime import datetime,timezone
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from phase2_6_finalize import summarize
from training import write_json

ROOT=Path(__file__).resolve().parent
DATA=ROOT/"results/phase3"
OUT=ROOT/"reports/phase4"


def csv_write(name,rows):
    if not rows:return
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with (OUT/name).open("w",newline="") as stream:
        w=csv.DictWriter(stream,fields);w.writeheader();w.writerows(rows)


def grouped(rows,keys,metrics):
    groups=defaultdict(list)
    for r in rows:groups[tuple(r[k] for k in keys)].append(r)
    result=[]
    for key,rs in groups.items():
        row=dict(zip(keys,key));row.update(seeds=len(rs),failed=sum(r.get("failed",False) for r in rs))
        for metric in metrics:
            values=[r[metric] for r in rs if r.get(metric) is not None]
            row[metric+"_mean"]=float(np.mean(values)) if values else None
            row[metric+"_std"]=float(np.std(values)) if values else None
        for label in ("standard_interior","deep_interior"):
            counts=sum(r.get(label+"_steps",0) for r in rs)
            if counts:
                sums=np.sum([r[label+"_squared_error_sums"] for r in rs],axis=0)
                row[label+"_pooled_steps"]=counts
                row[label+"_pooled_rmse"]=float(np.sqrt(sums.sum()/(counts*len(sums))))
                row[label+"_pooled_angle_rmse"]=float(np.sqrt(sums[0]/counts))
                row[label+"_pooled_velocity_rmse"]=float(np.sqrt(sums[1]/counts))
        result.append(row)
    return result


def main():
    progress=json.loads((DATA/"progress.json").read_text());assert progress["status"]=="complete"
    OUT.mkdir(parents=True,exist_ok=True)
    all_rows={}
    for system,folder in (("pendulum",DATA/"scalar/cases"),("franka",DATA/"panda/cases")):
        rows=[]
        for p in folder.glob("*.json"):rows.extend(json.loads(p.read_text()))
        expected=2800 if system=="pendulum" else 5600
        expected_seeds=set(range(2001,2051)) if system=="pendulum" else set(range(2101,2151))
        conditions=defaultdict(list)
        for row in rows:
            key=(row["mode"],row.get("task"),row["noise_multiplier"],row["method"])
            conditions[key].append(row["seed"])
        assert len(rows)==expected,(system,len(rows),expected)
        assert all(len(seeds)==50 and set(seeds)==expected_seeds for seeds in conditions.values()),system
        all_rows[system]=rows;csv_write(system+"_all_seeds.csv",rows)
    assert all("deep_interior_squared_error_sums" in r and "standard_interior_squared_error_sums" in r
               for r in all_rows["pendulum"]),"Every pendulum seed must retain both interior diagnostics"
    scalar_summary=grouped(all_rows["pendulum"],["mode","noise_multiplier","method"],
        ["rmse","violation_pct","near_boundary_violation_pct","outside_training_domain_pct",
         "standard_interior_rmse","deep_interior_rmse","standard_interior_angle_rmse","deep_interior_angle_rmse",
         "standard_interior_velocity_rmse","deep_interior_velocity_rmse"])
    panda_summary=summarize(all_rows["franka"])
    csv_write("pendulum_summary.csv",scalar_summary);csv_write("panda_summary.csv",panda_summary)
    representation=json.loads((DATA/"scalar/representation.json").read_text())
    csv_write("representation.csv",representation)
    for p in (DATA/"scalar").glob("sensitivity_*.json"):csv_write(p.stem+".csv",json.loads(p.read_text()))
    timings=json.loads((DATA/"scalar/timing.json").read_text())
    csv_write("pendulum_timing.csv",[dict(mode=r["mode"],method=r["method"],**r["complete_step_ms"],qp_mean_ms=r["qp_update_solve_ms"]["mean"]) for r in timings])
    panda_timing=json.loads((ROOT/"results/phase2_6_panda/timing.json").read_text())
    csv_write("panda_frozen_model_timing.csv",[dict(mode=r["mode"],task=r["task"],method=r["method"],noise_multiplier=r["noise_multiplier"],
        **r["complete_ms"],qp_mean_ms=r["qp_ms"]["mean"],qp_p95_ms=r["qp_ms"]["p95"]) for r in panda_timing["rows"]])
    csv_write("scalar_baseline_validation_candidates.csv",json.loads((DATA/"scalar/baseline_tuning_candidates.json").read_text()))
    csv_write("panda_baseline_validation_candidates.csv",json.loads((ROOT/"results/phase2_6_panda/baseline_tuning_candidates.json").read_text()))
    coverage=[]
    for path in sorted((DATA/"scalar/data").glob("*.npz")):
        with np.load(path) as a:
            mask=a["valid"];visited=a["states"][:,1:][mask]
            coverage.append(dict(split=path.stem,requested_episodes=mask.shape[0],steps_per_episode=mask.shape[1],
                requested_transitions=mask.size,valid_transitions=int(mask.sum()),terminated_episodes=int(a["terminated_episodes"]),
                valid_fraction=float(mask.mean()),valid_state_min=visited.min(0).tolist(),valid_state_max=visited.max(0).tolist(),
                state_clipping=False,treatment="valid-mask, no replacement noise realizations"))
    write_json(DATA/"scalar/data_coverage.json",coverage)
    csv_write("scalar_data_coverage.csv",coverage)
    plt.rcParams.update({"font.family":"DejaVu Serif","font.size":8,"pdf.fonttype":42,
                         "axes.spines.top":False,"axes.spines.right":False,"axes.grid":True,"grid.alpha":.15})
    palette={"CC-KMPC":"#0072B2","CC-KMPC-without-OOD":"#009E73","Det-KMPC":"#555555",
             "Det-KMPC+Filter":"#E69F00","DKUC":"#D55E00","Tube-KMPC":"#56B4E9","ESO-KMPC":"#CC79A7"}
    fig,axes=plt.subplots(2,3,figsize=(10,4.8),constrained_layout=True)
    for col,(system,task) in enumerate(zip(("pendulum","franka","franka"),(None,"eight","star"))):
        source=scalar_summary if system=="pendulum" else panda_summary
        for method,color in palette.items():
            rows=sorted([r for r in source if r["mode"]=="control-lifted" and r["method"]==method
                         and (task is None or r["task"]==task)],key=lambda r:r["noise_multiplier"])
            axes[0,col].plot([r["noise_multiplier"] for r in rows],[r["violation_pct_mean"] for r in rows],"o-",markersize=3,color=color,label=method)
            metric="rmse" if system=="pendulum" else "angle_rmse"
            axes[1,col].errorbar([r["noise_multiplier"] for r in rows],
                [r[metric+"_mean"] if r[metric+"_mean"] is not None else np.nan for r in rows],
                yerr=[r[metric+"_std"] or 0 for r in rows],fmt="o-",markersize=3,color=color,capsize=2)
            for r in rows:
                if r["failed"] and r["violation_pct_mean"] is not None:axes[0,col].plot(r["noise_multiplier"],r["violation_pct_mean"],"x",color="#222222",markersize=7)
        axes[0,col].set(title=system.capitalize()+(" / "+task if task else ""),ylabel="Any-face violation (%)")
        axes[1,col].set(xlabel="Deployment noise multiplier",ylabel="Physical RMSE" if system=="pendulum" else "Joint-angle RMSE (rad)")
    handles,labels=axes[0,0].get_legend_handles_labels();fig.legend(handles,labels,loc="outside lower center",ncol=4,frameon=False)
    fig.savefig(OUT/"q2_q3_50_seed_control.pdf",bbox_inches="tight");fig.savefig(OUT/"q2_q3_50_seed_control.png",dpi=300,bbox_inches="tight");plt.close(fig)
    table=["% 50 predeclared Monte Carlo seeds. Failed episodes retained and reported.",r"\begin{tabular}{llrrr}",r"\toprule",
           r"System & Method & RMSE & Viol. (\%) & Failed \\",r"\midrule"]
    for system,source in (("pendulum",scalar_summary),("panda",panda_summary)):
        for r in source:
            if r["mode"]!="control-lifted" or r["noise_multiplier"]!=1:continue
            label=system+("-"+r["task"] if system=="panda" else "")
            metric=r["angle_rmse_mean"] if system=="panda" else r["rmse_mean"]
            if metric is not None and r["violation_pct_mean"] is not None:
                table.append("%s & %s & %.5f & %.2f & %d \\\\"%(label,r["method"],metric,r["violation_pct_mean"],r["failed"]))
    table += [r"\bottomrule",r"\end{tabular}"]
    (OUT/"control_results_50_seeds.tex").write_text("\n".join(table)+"\n")
    import phase4_panels
    phase4_panels.main(ROOT,DATA,OUT,representation)
    totals={system:dict(episodes=len(rows),failed=sum(r["failed"] for r in rows),
                       completed_steps=sum(r["completed_steps"] for r in rows)) for system,rows in all_rows.items()}
    write_json(OUT/"verification.json",dict(source_sha256=hashlib.sha256((ROOT/"inputs/source.tex").read_bytes()).hexdigest(),
        systems=totals,seeds_per_condition=50,duffing_control_tables=False,all_pendulum_seeds_have_standard_and_deep_metrics=
        all("deep_interior_squared_error_sums" in r for r in all_rows["pendulum"]),
        independent_duffing_dimension_audit="results/duffing_independent_dimensions",panda_timing="results/phase2_6_panda/timing.json",
        export_code_sha256={name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in ("phase4_export.py","phase4_panels.py")}))
    (OUT/"PHASE3_PHASE4_REPORT.md").write_text("# Phase 3/4 完成记录\n\n50种子结果已自动导出，失败没有排除。倒立摆所有种子的标准/深内部RMSE、样本数与平方误差和均保留。Duffing仅Q1，独立维度重训结果继续使用已核验数据。正式结论应按CSV中的失败数、标准差和跟踪代价审阅，未自动改写稿件断言。\n\n"+json.dumps(totals,indent=2)+"\n")
    write_json(DATA/"phase4_progress.json",dict(status="complete",completed_utc=datetime.now(timezone.utc).isoformat(),
        figures=len(list(OUT.glob("*.pdf"))),latex_tables=len(list(OUT.glob("*.tex"))),report=str(OUT.relative_to(ROOT))))
    print("PHASE4_COMPLETE",totals,flush=True)


if __name__=="__main__":main()
