"""Isolated timings, concise review report and the user's Phase 3 health gate."""

import os
for key in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"):os.environ[key]="1"
from collections import Counter
import csv
import json
from pathlib import Path
from time import perf_counter
import subprocess
import numpy as np
import torch
from threadpoolctl import threadpool_limits,threadpool_info
import yaml
from phase2_6_panda import ROOT,OUT,REPORT,METHODS,TaskPanda,trained,controller_factory,write_json
from phase2_5_benchmark import core_load,statistics


def csv_write(name,rows):
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with (REPORT/name).open("w",newline="") as stream:
        writer=csv.DictWriter(stream,fields);writer.writeheader();writer.writerows(rows)


def summarize(rows):
    grouped={}
    for row in rows:grouped.setdefault((row["mode"],row["task"],row["noise_multiplier"],row["method"]),[]).append(row)
    records=[]
    for key,items in grouped.items():
        record=dict(zip(("mode","task","noise_multiplier","method"),key))
        record.update(seeds=len(items),failed=sum(r["failed"] for r in items),
                      completed_steps=sum(r["completed_steps"] for r in items))
        for metric in ("rmse","angle_rmse","velocity_rmse","interior_rmse","violation_pct","near_boundary_violation_pct",
                       "saturation_pct","midpoint_guard_steps","corridor_crossing_pairs","iteration_limit_steps",
                       "hard_filter_fallback_steps","numerical_restoration_steps","actual_control_ms_mean"):
            a=[r[metric] for r in items if r.get(metric) is not None]
            record[metric+"_mean"]=float(np.mean(a)) if a else None
            record[metric+"_std"]=float(np.std(a)) if a else None
        records.append(record)
    return records


def benchmark(config):
    torch.set_num_threads(1)
    if torch.get_num_interop_threads()!=1:torch.set_num_interop_threads(1)
    allowed=sorted(os.sched_getaffinity(0));freq={}
    for cpu in allowed:
        p=Path("/sys/devices/system/cpu/cpu%d/cpufreq/cpuinfo_max_freq"%cpu)
        freq[cpu]=int(p.read_text()) if p.exists() else 0
    cores=[c for c in allowed if freq[c]==max(freq.values())]
    # Choose an idle performance core using available per-core idle fractions.
    first=core_load()
    import time
    time.sleep(.25)
    last=core_load()
    cpu=min(cores,key=lambda c:1-(last[c][1]-first[c][1])/max(last[c][0]-first[c][0],1))
    os.sched_setaffinity(0,{cpu})
    settings=json.loads((OUT/"baseline_tuning.json").read_text())
    records=[]
    with threadpool_limits(limits=1):
        for mode in ("control-lifted","bilinear"):
            model,head=trained(mode,config);linear,_=trained("linear",config)
            for task in ("eight","star"):
                plant=TaskPanda(config["systems"]["franka"],config["selected_tasks"][task])
                try:
                    for multiplier in (1,3):
                        for method in METHODS:
                            chosen=linear if method in ("DKUC","Tube-KMPC","ESO-KMPC") else model
                            c=controller_factory(method,chosen,head,plant,config,settings[task])
                            with np.load(OUT/"traces"/mode/task/("%s_%dx.npz"%(method,multiplier))) as a:
                                states,ref=a["states"],a["reference"]
                            complete=[];qp=[];warnings=0;failure=None
                            for k in range(min(325,len(states)-1)):
                                try:
                                    start=perf_counter();c.compute(states[k],ref[k:k+6]);elapsed=1000*(perf_counter()-start)
                                except Exception as error:failure="%s: %s"%(type(error).__name__,error);break
                                if k>=25:
                                    complete.append(elapsed);qp.append(c.info["qp_ms"]);warnings+=int(c.info.get("iteration_limit_warning",False))
                            row=dict(mode=mode,task=task,noise_multiplier=multiplier,method=method,
                                complete_ms=statistics(complete),qp_ms=statistics(qp),iteration_warnings=warnings,
                                failure=failure,solver_setups=c.qp.setup_count,
                                hessian_conditioning=c.nominal.qp.scaling_audit if hasattr(c,"nominal") else c.qp.scaling_audit)
                            records.append(row);write_json(OUT/"timing.json",dict(rows=records,metadata=dict(
                                cpu=subprocess.run(["lscpu"],capture_output=True,text=True).stdout,
                                cpu_affinity=[cpu],threadpools=threadpool_info(),load_average=os.getloadavg(),
                                evaluation_and_training_complete=True,
                                scope="25 warmups then300 complete compute calls on saved representative states; plant/reference/IO excluded")))
                            print("TIMING26",mode,task,multiplier,method,row["complete_ms"],flush=True)
                finally:plant.close()
    return records


def main():
    assert json.loads((OUT/"completed_evaluation.json").read_text())["attempted"]==560
    config=yaml.safe_load((OUT/"config.locked.yaml").read_text())
    REPORT.mkdir(exist_ok=True,parents=True)
    rows=json.loads((OUT/"control_all_seeds.json").read_text());summary=summarize(rows)
    write_json(OUT/"control_summary.json",summary)
    csv_write("control_all_seeds.csv",rows);csv_write("control_summary.csv",summary)
    timings=benchmark(config)
    csv_write("timing.csv",[dict(mode=r["mode"],task=r["task"],noise_multiplier=r["noise_multiplier"],method=r["method"],
        **r["complete_ms"],qp_mean=r["qp_ms"]["mean"],qp_p95=r["qp_ms"]["p95"],warnings=r["iteration_warnings"]) for r in timings])
    required=[r for r in rows if r["mode"]=="control-lifted" and r["method"]!="Det-KMPC+Filter"]
    required_conditions=[r for r in summary if r["mode"]=="control-lifted" and r["method"]!="Det-KMPC+Filter"]
    numeric_failures=[r for r in required if r["failed"] and not r["failure"].startswith("OperatingDomainExit")]
    precision=json.loads((OUT/"precision_audit_summary.json").read_text())
    checks=dict(required_240_conditions_attempted=len(required)==240,
                required_completion_at_least_97_5pct=sum(not r["failed"] for r in required)>=234,
                at_most_one_domain_exit_per_condition=all(r["failed"]<=1 for r in required_conditions),
                no_runtime_or_timeout_failures=not numeric_failures,
                no_nonfinite_soft_restorations=not any(r["numerical_restoration_steps"] for r in required),
                precision_effect_under_0_1sigma=precision["maximum_induced_state_gap_over_sigma"]<.1,
                all_representative_timing_samples=all(r["complete_ms"]["samples"]==300 and r["failure"] is None
                    for r in timings if r["mode"]=="control-lifted" and r["method"]!="Det-KMPC+Filter"),
                timing_finite=all(r["complete_ms"]["mean"] is not None and np.isfinite(r["complete_ms"]["mean"])
                    for r in timings if r["mode"]=="control-lifted" and r["method"]!="Det-KMPC+Filter"))
    healthy=all(checks.values())
    health=dict(checks=checks,passed=healthy,phase3_start_authorized=healthy,
                p95_under_2ms_required=False,bilinear_full_completion_required=False,
                required_complete=sum(not r["failed"] for r in required),required_total=len(required),
                all_complete=sum(not r["failed"] for r in rows),all_total=len(rows),phase3_started=False)
    write_json(OUT/"health_gate.json",health)
    bound=json.loads((OUT/"torque_bounds.json").read_text())
    lines=["# Phase 2.6 Panda 复检简报","",
        "已通过新放行标准，可进入 Phase 3。" if healthy else "尚未通过新放行标准，Phase 3 未启动。","",
        "400/80/80×250 条轨迹已按新力矩盒重采，seed11 三种模型与必要头部已重训。Stage I 用预声明混合噪声覆盖状态域，Stage II 只用标称轨迹。旧结果完整保留。","",
        "软件力矩界 N m 为 `%s`，重力补偿与物理 Q/R 不变。增加参考幅值至1.2、频率系数至1.5，小幅关节角度半宽至少0.06rad。全部七控制器共享输入盒、安全集、风险、松弛权重和数值配置。"%(", ".join("%.4f"%v for v in bound["software"])) ,"",
        "OSQP eps_abs=eps_rel=1e-4、polish=False、max_iter=600；固定 rho=%g，adaptive_rho=%s，未启用每25次的分解调整。输入与松弛变量精确单位变换。达到迭代上限的有限解先投影输入、补足松弛，再返回并逐步计数，不再抛超时中断。中点保护对所有相反安全面共同施加，触发另计，触发后的风险收紧不再具有原未经截断的 Gaussian/Cantelli 保证。"%(config["controller"]["rho"],config["controller"]["adaptive_rho"]),"",
        "另做了明确的物理超参调整：所有七控制器共同采用验证集选出的 w1=%g、w2=%g。候选为(1e4,1e5)/(100,1000)/(10,100)/(1,100)，相同验证种子3201、六方法、两任务、两噪声倍率。按失败数、平均越界、平均角度误差排序，完整候选见 shared_penalty_candidates.json。该权重调整会改变优化权衡，与上述不改变数学问题的单位变换严格区分；物理Q/R与模型未改。"%(config["controller"]["slack_w1"],config["controller"]["slack_w2"]),"",
        "Tube 与标称协方差头一样，仅用验证集中的 nominal-sigma 轨迹校准残差尺度。混合噪声数据只用于 Stage I 状态/输入覆盖，不把3x过程噪声混入标称Tube。Tube/ESO仍各用同预算四候选验证选择，原始管裕度、所有候选与保护次数保留。","",
        "24个相同 QP 的1e-4/1e-8对照，最大物理力矩差 %.6g N m，最大一步状态差 %.5f sigma。力矩和状态噪声单位不同，后一比值用于可解释的扰动比较。初版缩放误差更大，已归档；最终缩放/rho按固定验证QP选择。"%(precision["maximum_physical_torque_gap_nm"],precision["maximum_induced_state_gap_over_sigma"]),"",
        "| 模式 | 方法 | 完成/40 | Eight1x越界%% | Eight3x越界%% | Star1x越界%% | Star3x越界%% |","|---|---|---|---|---|---|---|"]
    for mode in ("control-lifted","bilinear"):
        for method in METHODS:
            selected=[r for r in summary if r["mode"]==mode and r["method"]==method]
            cells=[]
            for task,b in (("eight",1),("eight",3),("star",1),("star",3)):
                r=next(r for r in selected if r["task"]==task and r["noise_multiplier"]==b)
                cells.append("—" if r["violation_pct_mean"] is None else "%.2f"%r["violation_pct_mean"])
            lines.append("| %s | %s | %d/40 | %s |"%(mode,method,40-sum(r["failed"] for r in selected)," | ".join(cells)))
    lines += ["","越界率为完成前缀的逐种子均值；失败数与完成步数另列，不以截断前缀宣称安全。Filter 硬不可行或没有可行迭代时转同目标软恢复，逐步计数。完整RMSE、标准差和所有计数见CSV。","",
              "Filter 的最小干预目标定义为 sum_j((u_j-u_nom,j)/task_limit_j)^2，名义MPC仍使用全方法共享的物理Q/R。相较之前直接以微小R对角作Filter投影权重，这一目标明确按任务力矩盒归一化，避免小力矩轴数值失去干预代价精度。该基线目标修订通过独立验证种子3201的1x/3x核验；所有10测试种子的Filter均重新评估，旧指标归档。","",
              "必需六方法的完成数为 %d/%d，全部七方法两模式为 %d/%d。QP迭代上限告警步总数 %d，非有限解恢复步 %d，中点保护触发步 %d，原始双边收紧交叉面次 %d，Filter硬不可行/无可行迭代恢复步 %d。"%(
                  sum(not r["failed"] for r in required),len(required),sum(not r["failed"] for r in rows),len(rows),
                  sum(r["iteration_limit_steps"] for r in rows),sum(r["numerical_restoration_steps"] for r in rows),
                  sum(r["midpoint_guard_steps"] for r in rows),sum(r["corridor_crossing_pairs"] for r in rows),
                  sum(r["hard_filter_fallback_steps"] for r in rows)),"",
              "最终锁定数值单位：输入对角单位乘子=%g，松弛单位因子=%g，整项目标单位乘子=%g。这些正对角/正标量转换不改变已选定物理QP的最优解；与从原权重调至验证选中权重的超参调整分开记录。"%(
                  config["controller"].get("input_unit_factor",1),config["controller"].get("slack_unit_factor",1),config["controller"].get("objective_unit_scale",1)),"",
              "| 模式 | 任务/噪声 | CC完整均值±SD ms | P95 ms | QP均值 ms |","|---|---|---|---|---|"]
    for r in timings:
        if r["method"]=="CC-KMPC":
            t=r["complete_ms"]
            lines.append("| %s | %s/%dx | %s | %s | %s |"%(r["mode"],r["task"],r["noise_multiplier"],
                "—" if t["mean"] is None else "%.3f±%.3f"%(t["mean"],t["std"]),
                "—" if t["p95"] is None else "%.3f"%t["p95"],
                "—" if r["qp_ms"]["mean"] is None else "%.3f"%r["qp_ms"]["mean"]))
    lines += ["","单线程固定性能核，训练和并行评估均结束，25步预热及300步完整控制调用。植物积分、参考生成与IO在计时外。P95<2ms与Bilinear全完赛按用户新要求不作为阻断条件。","",
              "倒立摆 Phase3 将对全部50种子记录标准内部(<0.9边界)、深内部(<0.7边界且覆盖未来H-1参考步)的角度、速度、综合RMSE，以及样本数和平方误差和。"]
    for name,passed in checks.items():lines.append("- %s: %s"%(name,"PASS" if passed else "FAIL"))
    (REPORT/"PHASE2_6_PANDA_REPORT.md").write_text("\n".join(lines)+"\n")
    print("HEALTH26",health,flush=True)


if __name__=="__main__":main()
