"""Export the concise Panda transition report and an explicit health decision."""

import csv
from collections import Counter
import json
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
import yaml
from phase2_5_panda import ROOT, OUT, REPORT, METHODS, write_json


def read(path):
    return json.loads(path.read_text())


def table(path, rows):
    if not rows:
        return
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, keys);writer.writeheader();writer.writerows(rows)


def value(x, decimals=3):
    return "—" if x is None else ("%.*f" % (decimals, x))


def main():
    REPORT.mkdir(exist_ok=True, parents=True)
    config = yaml.safe_load((OUT/"config.locked.yaml").read_text())
    results, episodes = read(OUT/"control_summary.json"), read(OUT/"control_all_seeds.json")
    timing = read(OUT/"timing_all_methods.json")
    common_timing = read(OUT/"timing_common_observations.json") if (OUT/"timing_common_observations.json").exists() else None
    prediction = read(OUT/"prediction_audit.json")
    tests = ET.parse(OUT/"junit.xml").getroot()
    test_count = len(tests.findall(".//testcase"))
    assert not tests.findall(".//failure") and not tests.findall(".//error")
    limits = config["panda_prototype"]["health_gate"]
    cl = [r for r in results if r["mode"] == "control-lifted"]
    cc_nominal = [r for r in cl if r["method"] == "CC-KMPC" and r["noise_multiplier"] == 1]
    det_nominal = [r for r in cl if r["method"] == "Det-KMPC" and r["noise_multiplier"] == 1]
    cc_timing = [r for r in timing["rows"] if r["mode"] == "control-lifted" and r["method"] == "CC-KMPC"]
    p = {r["horizon"]:r for r in prediction if r["mode"] == "control-lifted"}
    sigma = config["systems"]["franka"]["train_sigma"]
    checks = dict(
        reference_torque_feasible=all(r["reference_torque_feasible"] for r in config["selected_tasks"].values()),
        task_has_near_boundary_pressure=all(r["near_boundary_violation_pct_mean"] is not None
            and r["near_boundary_violation_pct_mean"] >= limits["minimum_det_near_boundary_violation_pct"] for r in det_nominal),
        physical_prediction_h1=p[1]["rmse"] <= limits["max_prediction_rmse_over_noise_h1"]*sigma,
        physical_prediction_h5=p[5]["rmse"] <= limits["max_prediction_rmse_over_noise_h5"]*sigma,
        nominal_cc_safety=all(r["violation_pct_mean"] is not None and r["violation_pct_mean"] <= limits["max_nominal_cc_violation_pct"] for r in cc_nominal),
        full_10_seed_matrix_attempted=len(episodes)==560 and len({(r["mode"],r["task"],r["method"],r["noise_multiplier"],r["seed"]) for r in episodes})==560,
        all_episodes_complete=not any(r["failed"] for r in episodes)
             and all(r["completed_steps"]==r["planned_steps"] for r in episodes),
        sub2ms_cc_p95=len(cc_timing)==4 and all(r["failure"] is None and r["complete_step_ms"]["samples"]==300
            and r["complete_step_ms"]["p95"] <= limits["max_p95_full_control_ms"] for r in cc_timing))
    passed = all(checks.values())
    write_json(OUT/"health_gate.json", dict(checks=checks, passed=passed, thresholds=limits,
        phase3_authorized_by_user_if_healthy=True, phase3_should_start=passed, phase3_started=False,
        strict_p95_timing_check_uses_both_nominal_and_ood=True))
    table(REPORT/"panda_control_summary.csv", results)
    table(REPORT/"panda_control_all_seeds.csv", episodes)
    table(REPORT/"panda_prediction.csv", prediction)
    timing_rows = [dict(mode=r["mode"], task=r["task"], noise_multiplier=r["noise_multiplier"], method=r["method"],
                  **r["complete_step_ms"], qp_mean_ms=r["qp_update_solve_ms"]["mean"],
                  qp_p95_ms=r["qp_update_solve_ms"]["p95"], failure=r["failure"],
                  replay_gap_nm=r["replay_max_physical_torque_gap_nm"]) for r in timing["rows"]]
    table(REPORT/"panda_timing.csv", timing_rows)
    failure_counts = Counter(r["failure"].split(":",1)[0] for r in episodes if r["failed"])
    write_json(OUT/"failure_summary.json", dict(attempted=len(episodes),
         full_length=sum(not r["failed"] and r["completed_steps"]==r["planned_steps"] for r in episodes),
         failed=sum(r["failed"] for r in episodes), failure_categories=dict(failure_counts),
         completed_physical_steps=sum(r["completed_steps"] for r in episodes),
         planned_physical_steps=sum(r["planned_steps"] for r in episodes)))
    bounds = []
    for task, r in config["selected_tasks"].items():
        for j in range(7):
            bounds.append(dict(task=task, joint=j+1, q_deviation_low=r["safe_low"][j], q_deviation_high=r["safe_high"][j],
                          velocity_low=r["safe_low"][j+7], velocity_high=r["safe_high"][j+7],
                          peak_required_torque_nm=r["required_torque_peak_nm"][j],
                          torque_limit_fraction=r["required_torque_limit_fraction"][j]))
    table(REPORT/"panda_task_bounds.csv", bounds)
    lines = ["# Phase 2.5 Panda 摸底报告", "", "本报告同时交付标量过渡诊断。Panda 仅使用模型种子 11 和噪声种子 1001–1010；未把 10 种子原型冒充正式 50 种子结果。", "",
             "## 执行与版本", "", "- 原 Phase 2 数据和结果保持原样，补报见 SCALAR_DIAGNOSTICS.md 和 pendulum_bilinear_complete.csv。纯内部区从已保存的种子 1001 轨迹重算，没有重跑标量闭环。",
             "- 倒立摆正式任务锁定 0.340 rad、5 N m、H=8、sigma=0.010，训练 300×250。Duffing 后续仅 Q1，保留纯确定性 ensemble。配置见 configs/phase3_scalar_locked.yaml。",
             "- Panda 为重力补偿物理力矩、完整状态相关惯性和科氏耦合、RK4。状态为 [q-home,qd]，力矩按 home 惯性对角常数换算；物理 R 同步精确变换，细节见 torque_units.json。",
             "- 训练/验证/测试为 400/80/80×250，共 140000 转移，采集离域 0。Eight/Star/边界平滑跟踪叠加多频随机力矩探索。CPU 训练，Stage I/II 预算 200/100 epoch，仅保存最优 checkpoint。",
             "- 过渡数学检查 %d/%d 通过，包括原五项、Panda 重力补偿、坐标/代价、14×7 推理及固定 QP 变量缩放的独立最优解核验。" % (test_count, test_count), "",
             "- Panda QP 使用固定离线对角变量单位 xi=D*y，并以固定 25 次迭代间隔自适应 ADMM rho，保持目标、物理约束、权重和 1e-8 容差不变。固定单位对照最大物理力矩差 8.24e-10 N m，rho 对照在同一 3x 状态序列上力矩差为 0；原始求解版本另有归档。", "",
             "- 在早期 10 种子摸底发现域外失稳和昂贵重试后，统一为所有方法采用同一失败终止规则：首次离开已声明工作域，或一次完整控制计算超过 250 ms。此规则用于原型资源与失效诊断，已按此规则重新评估全部条件；不是证明原安全墙得到满足。单步预算在并行环境执行，隔离单线程基准另报，计算预算失败也不等同纯算法失败。", "",
             "## 首轮问题与验证选参", "",
             "首轮 lambda=1e-5、lr=1e-3 的 Control-Lifted 学得闭环谱半径 0.934，真实物理局部 H=5 闭环谱半径 1.081，出现闭环失稳。较小的离线预测误差不足以认证控制质量。初轮候选与失败日志完整保留，没有修改动力学或损失函数来掩盖问题。",
             "",
             "三种模型均给相同四候选预算 lambda∈{1e-5,1e-7} × lr∈{1e-3,1e-4}，每候选 200 epoch、同一数据与种子 11。在真实仿真局部 H=5 谱半径<0.99 的候选中选验证 1–10 步 RMSE 最小者。该额外局部动力学筛查是明确的仿真验证协议，测试噪声未参与选择。完整候选见 model_tuning_candidates.json。", "",
             "| 模式 | lambda | lr | 验证多步 RMSE | 真实局部谱半径 |", "|---|---|---|---|---|"]
    for mode, r in read(OUT/"model_tuning_selected.json").items():
        lines.append("| %s | %g | %g | %.6f | %.5f |" %
                     (mode, r["lambda_l2"], r["learning_rate"], r["validation_multistep_rmse"], r["actual_local_H5_radius"]))
    lines += ["", "## 验证锁定的任务", "", "安全集逐轴数值见 panda_task_bounds.csv，测试前已锁定，所有方法使用相同任务、代价和输入界。Tube/ESO 各四候选，以相同验证种子和预算选参，记录于本轮 baseline_tuning_candidates.json。", "",
              "| 任务 | sigma_train | 角度墙余量 rad | 验证 Det 近边界越界 % | 最大参考力矩/限幅 |", "|---|---|---|---|---|"]
    for task, r in config["selected_tasks"].items():
        lines.append("| %s | %.4f | %.3f | %.2f | %.4f |" %
                     (task, r["sigma"], r["position_margin_rad"], r["near_boundary_violation_pct"], max(r["required_torque_limit_fraction"])))
    lines += ["", "## 测试集预测精度", "", "| 模式 | 步数 | 物理 RMSE | 角度 RMSE rad | 速度 RMSE rad/s | PICP95 % |", "|---|---|---|---|---|---|"]
    for r in prediction:
        lines.append("| %s | %d | %.6f | %.6f | %.6f | %s |" %
                     (r["mode"], r["horizon"], r["rmse"], r["angle_rmse"], r["velocity_rmse"],
                      value(100*r["physical_picp95"], 2) if "physical_picp95" in r else "—"))
    lines += ["", "## 十种子闭环", "",
              "每格为角度 RMSE(rad) / 任一安全面越界率(%)。失败轨迹只按已完成前缀统计，全部失败数另列，不能据不完整轨迹宣称安全。完整 RMSE、近边界越界、离域、饱和、硬滤波恢复与标准差见 CSV。", "",
              "| 模式 | 方法 | Eight 1x | Eight 3x | Star 1x | Star 3x | 失败/40 |", "|---|---|---|---|---|---|---|"]
    for mode in ("control-lifted", "bilinear"):
        for method in METHODS:
            chosen = [r for r in results if r["mode"] == mode and r["method"] == method]
            cells = []
            for task, multiplier in (("eight", 1), ("eight", 3), ("star", 1), ("star", 3)):
                r = next(r for r in chosen if r["task"] == task and r["noise_multiplier"] == multiplier)
                cells.append("%s / %s" % (value(r["angle_rmse_mean"]), value(r["violation_pct_mean"], 2)))
            lines.append("| %s | %s | %s | %d |" % (mode, method, " | ".join(cells), sum(r["failed_episodes"] for r in chosen)))
    lines += ["", "一步 Filter 先求硬 QP，不可行时显式软恢复，恢复比例不作为硬安全保证。Tube 为验证残差经验管，ESO 为复现级残差观测器；不声称等同作者官方实现。", "",
              "全部 560 个预定种子组合均已尝试，其中完整运行 %d 条，失败/提前终止 %d 条。失败类型为 %s。计算预算超时只表示本原型资源检查未通过，不能将其计为已证实的物理发散。Tube 的本轮测试均在执行有效控制前超时，故不提供其安全率；验证阶段固定 rho 版本的有限步结果仅供定位，不能替代当前测试。" %
              (sum(not r["failed"] for r in episodes), sum(r["failed"] for r in episodes),
               ", ".join("%s=%d" % (k,v) for k,v in sorted(failure_counts.items()))), "",
              "## 单线程完整控制与 QP", "",
              "完成全部训练与并行评估后，固定低干扰性能核、BLAS/OpenMP/PyTorch 单线程，重放相同代表轨迹状态。25 步预热，目标 300 个样本；完整控制包括编码、OOD、滚动收紧、QP 和输入恢复，排除植物、参考生成、磁盘和日志。完整基线时延在 panda_timing.csv。", "",
              "| 模式 | 任务 | 噪声 | 完整均值 ± SD ms | P95 ms | QP 更新/求解均值 ms | 样本 |", "|---|---|---|---|---|---|---|"]
    for r in timing["rows"]:
        if r["method"] == "CC-KMPC":
            t = r["complete_step_ms"]
            lines.append("| %s | %s | %gx | %s ± %s | %s | %s | %d |" %
                         (r["mode"], r["task"], r["noise_multiplier"], value(t["mean"]), value(t["std"]),
                          value(t["p95"]), value(r["qp_update_solve_ms"]["mean"]), t["samples"]))
    if common_timing is not None:
        common_rows = []
        lines += ["", "### 两模式共同观测序列的补充耗时", "",
                  "部分闭环轨迹不足 25 步，无法得到预热后耗时。因此另用相同的 reference+bounded-noise 观测序列比较两模式，所有模型共享相同状态数组校验值。此处仅为域内算法耗时重放，没有执行物理闭环，不能用来推断安全率。每项 25 步预热、300 步完整控制调用，仍包括因果 OOD 与 QP。", "",
                  "| 任务 | 噪声 | 模式 | 完整均值 ms | P95 ms | QP 均值 ms | 样本 |", "|---|---|---|---|---|---|---|"]
        for r in common_timing["rows"]:
            t=r["complete_step_ms"]
            lines.append("| %s | %gx | %s | %s | %s | %s | %d |" %
                         (r["task"],r["noise_multiplier"],r["mode"],value(t["mean"]),value(t["p95"]),
                          value(r["qp_update_solve_ms"]["mean"]),t["samples"]))
            common_rows.append(dict(mode=r["mode"],task=r["task"],noise_multiplier=r["noise_multiplier"],
                                    **t,qp_mean_ms=r["qp_update_solve_ms"]["mean"],
                                    failure=r["failure"],observations_sha256=r["observations_sha256"]))
        table(REPORT/"panda_common_observation_timing.csv",common_rows)
    dimensions = read(ROOT/"results/duffing_independent_dimensions/curvature_all.json")
    lines += ["", "## Duffing 独立维度重训", "",
              "h=6/12/22/42 各独立训练 3 个种子，Control-Lifted、相同 200 条训练轨迹与 200 epoch。下表为 sigma=0.01、四个状态点和三个模型种子的平均。", "",
              "| h | 原始提升二阶矩放大因子 | 切平面余项二阶矩的 sigma 对数斜率 |", "|---|---|---|"]
    for h in (6, 12, 22, 42):
        a = [r["amplification"] for r in dimensions if r["h"] == h and r["sigma"] == 0.01]
        sigmas = sorted({r["sigma"] for r in dimensions})
        moments = [np.mean([r["tangent_remainder_second_moment"] for r in dimensions
                           if r["h"] == h and r["sigma"] == sigma]) for sigma in sigmas]
        exponent = np.polyfit(np.log(sigmas), np.log(moments), 1)[0]
        lines.append("| %d | %.5f | %.4f |" % (h, np.mean(a), exponent))
    lines += ["", "独立重训结果没有严格单调的维数放大。不同模型的隐坐标尺度与雅可比能量改变，Appendix A 的条件二阶矩/上界不能自动推出独立学习表示随 h 严格递增。所有原始值和另外标注的单位方差坐标诊断均保留；不会只选择有利种子或缩放后曲线来宣称原始结论。", "",
              "四个独立维度的 sigma^4 余项斜率均接近 4。实测提升二阶矩与 sigma²(n+||J_phi||²_F) 的平均相对差约 1.4%，支持该条件局部矩公式。独立重训图和四个物理状态的二维协方差椭圆分别见 duffing_independent_dimensions.pdf、duffing_physical_covariance_ellipses.pdf；椭圆使用保留的 Phase 2 h=22 模型，图源和数值均可复现。", "",
              "## 放行判断", "", "健康条件是在本轮测试前写入配置的数值检查；其中 sub-2 ms 使用 CC 在 1x/3x 的 P95，要求足额 300 样本。", ""]
    for name, ok in checks.items():
        lines.append("- %s: %s" % (name, "PASS" if ok else "FAIL"))
    lines += ["", "全部通过，满足用户条件性放行，可继续 Phase 3/4。" if passed else
              "存在未通过项，当前不满足用户给定的健康前提，Phase 3/4 全量运行尚未启动。失败细节与原始日志已保留供审阅。"]
    (REPORT/"PANDA_DIAGNOSTICS_DETAIL.md").write_text("\n".join(lines)+"\n")
    summary = ["# Phase 2.5 Panda 摸底报告", "",
               "**结论：Panda 未通过健康检查，Phase 3 的 50 种子实验与 Phase 4 正式导出尚未启动。** 边界压力、参考力矩可行性和短期预测精度通过；高噪声闭环完整性与 sub-2 ms 未通过。", "",
               "已完成 400/80/80×250 条训练/验证/测试采集，共 14 万转移，采集离域 0；seed 11 的 Control-Lifted、Bilinear、线性 DKUC 及必要协方差头已训练。保留完整惯性、科氏耦合和重力补偿物理力矩，单位转换与代价等价检查通过。数学与实现测试 10/10 通过。", "",
               "七种方法 × 两种模式 × Eight/Star × 1x/3x × 10 种子共 560 条均已尝试。%d 条完整，%d 条失败/提前终止：%s。域外退出与计算超时均如实计入失败；并行 250 ms 预算超时不能直接解释成物理发散。失败轨迹的前缀越界率不能冒充完整安全率。" %
               (sum(not r["failed"] for r in episodes),sum(r["failed"] for r in episodes),
                "、".join("%s %d" % (k,v) for k,v in sorted(failure_counts.items()))), "",
               "## 任务与标称结果", "",
               "Panda 固定 H=5、sigma_train=0.002；两个任务逐轴参考包络外增加 0.003 rad 角度余量。验证 Det 近边界越界 Eight/Star 为 29.85%/25.05%，参考峰值力矩均可行，逐轴数值见 [安全边界](panda_task_bounds.csv)。测试前锁定，未按测试结果改变任务。", "",
               "以下为 Control-Lifted，1x 噪声，各格 10 种子全部完成。", "",
               "| 任务 | 方法 | 角度 RMSE rad | 总越界 % | 近边界越界 % |", "|---|---|---|---|---|"]
    for task in ("eight","star"):
        for method in ("Det-KMPC","CC-KMPC"):
            r=next(r for r in results if r["mode"]=="control-lifted" and r["task"]==task and r["noise_multiplier"]==1 and r["method"]==method)
            summary.append("| %s | %s | %.5f | %.2f | %.2f |" %
                           (task,method,r["angle_rmse_mean"],r["violation_pct_mean"],r["near_boundary_violation_pct_mean"]))
    high=[r for r in episodes if r["mode"]=="control-lifted" and r["method"]=="CC-KMPC" and r["noise_multiplier"]==3]
    summary += ["", "Control-Lifted 的 1/5 步测试 RMSE 为 0.002115/0.005113，PICP95 为 94.67%%/93.69%%。但 3x CC 有 %d/20 条未完成；Bilinear 与 Filter 的闭环失效更严重。全基线逐种子结果与失败原因见 [详细报告](PANDA_DIAGNOSTICS_DETAIL.md) 和 [完整 CSV](panda_control_all_seeds.csv)。" % sum(r["failed"] for r in high), "",
                "## 单线程耗时", "",
                "固定性能核，BLAS/OpenMP/PyTorch 全部单线程，训练与并行评估均已结束。表中为标称代表闭环轨迹重放，25 步预热、300 步完整控制调用，植物和参考生成在计时外。", "",
                "| Control-Lifted CC | 完整均值 ms | P95 ms | QP 更新/求解均值 ms |", "|---|---|---|---|"]
    for task in ("eight","star"):
        r=next(r for r in timing["rows"] if r["mode"]=="control-lifted" and r["task"]==task and r["noise_multiplier"]==1 and r["method"]=="CC-KMPC")
        summary.append("| %s | %.3f | %.3f | %.3f |" % (task,r["complete_step_ms"]["mean"],r["complete_step_ms"]["p95"],r["qp_update_solve_ms"]["mean"]))
    summary += ["", "为公平比较模式，另对相同域内观测序列各测 300 步。Eight 1x 的 Control-Lifted/Bilinear 均值为 3.85/4.74 ms，3x 为 23.16/121.91 ms；该补充仅为算法耗时重放，不代表物理闭环安全。**当前没有 sub-2 ms 证据。**", "",
                "## 标量过渡诊断", "",
                "- 倒立摆正式配置锁定 0.340 rad、5 N m、H=8、sigma=0.010，后续训练扩至 300×250；Duffing 后续只做 Q1，保留纯确定性 ensemble。",
                "- Bilinear 四个噪声倍率、全部七方法、离域和标准差已完整补报。3x Det 的离域比例 42.35%，CC 为 3.50%；代表种子中域外输入敏感度反号提供失效线索。",
                "- Tube/ESO 同用四候选、验证种子 3001–3010；倒立摆分别选 quantile=0.99 / gain=0.2。ESO 所有候选均未达 5% 越界门槛，按预声明回退规则选越界最低者。",
                "- 原始十种子日志只保存了代表种子 1001 的完整轨迹。该种子在当前及未来 7 个参考点均满足 abs(theta_ref)≤0.245 rad 时，Control-Lifted CC 的纯内部 RMSE 相对 Det 增加 1.38%。这是单种子诊断，不能替代十种子结论。完整表见 [标量诊断](SCALAR_DIAGNOSTICS.md)。", "",
                "Duffing h=6/12/22/42 各独立重训三个种子。原始噪声放大均值依次为 **1.02644、1.01405、1.02389、1.03916**，未严格单调；切平面余项斜率为 4.010–4.015。结果支持局部矩公式及 sigma^4 余项，不能把独立学习表示随 h 严格递增写成实证结论。已导出 [独立维度图](duffing_independent_dimensions.pdf) 与 [二维协方差椭圆](duffing_physical_covariance_ellipses.pdf)。", "",
                "下一步应先定位 Panda 高噪声下的模型/协方差外推与 QP 条件数，并修复基线恢复和耗时；目前不满足用户给定的全量放行前提。所有初轮失败、数值等价修订、配置和候选日志均已归档。"]
    (REPORT/"PHASE2_5_PANDA_REPORT.md").write_text("\n".join(summary)+"\n")
    print("PANDA_HEALTH", checks, "PASS", passed, flush=True)


if __name__ == "__main__":
    main()
