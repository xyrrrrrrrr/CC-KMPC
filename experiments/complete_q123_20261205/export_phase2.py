"""Export auditable prototype CSV tables, figures and a Chinese review report."""

import csv
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import yaml
from training import write_json


ROOT = Path(__file__).resolve().parent
DATA = ROOT/"results/phase2_v2"
OUT = ROOT/"reports/phase2"
OUT.mkdir(parents=True, exist_ok=True)


def read(path):
    return json.loads(path.read_text())


def csv_export(path, rows):
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, keys)
        writer.writeheader()
        writer.writerows(rows)


def format_value(value, decimals=3):
    return "—" if value is None else ("%.*f" % (decimals, value))


def main():
    control = read(DATA/"control_summary.json")
    representation = read(DATA/"representation.json")
    timings = read(DATA/"timing_all_methods.json")
    episodes = read(DATA/"control_all_seeds.json")
    selected = read(DATA/"selected_task.json")
    tuning = read(DATA/"baseline_tuning.json")
    cfg = yaml.safe_load((DATA/"evaluation_config.yaml").read_text())
    csv_export(OUT/"control_all_seeds.csv", episodes)
    csv_export(OUT/"control_summary.csv", control)
    csv_export(OUT/"representation.csv", representation)
    timing_rows = [dict(system=r["system"], mode=r["mode"], method=r["method"],
                        **r["complete_step_ms"], qp_mean=r["qp_update_solve_ms"]["mean"],
                        qp_p95=r["qp_update_solve_ms"]["p95"]) for r in timings]
    csv_export(OUT/"timing.csv", timing_rows)
    sensitivity = []
    for p in DATA.glob("sensitivity_*.json"):
        sensitivity += read(p)
    csv_export(OUT/"sensitivity.csv", sensitivity)
    dare, e2e = [], []
    for p in (DATA/"diagnostics").glob("*/dare.json"):
        dare += read(p)
    csv_export(OUT/"dare.csv", dare)
    curvature = []
    for p in (DATA/"diagnostics").glob("*/curvature.json"):
        system, mode = p.parent.name.split("_", 1)
        curvature.extend(dict(system=system, mode=mode, **r) for r in read(p))
    csv_export(OUT/"curvature.csv", curvature)
    for p in (DATA/"models").glob("*/*/*/E2E/e2e_summary.json"):
        row = read(p)
        e2e.append(dict(system=p.parents[3].name, mode=p.parents[2].name, seed=int(p.parents[1].name),
                        initial_latent_norm=row["initial"]["latent_norm_mean"],
                        final_latent_norm=row["selected"]["latent_norm_mean"],
                        initial_rmse=row["initial"]["physical_10step_rmse"],
                        final_rmse=row["selected"]["physical_10step_rmse"],
                        initial_latent_variance=row["initial"]["latent_variance_mean"],
                        final_latent_variance=row["selected"]["latent_variance_mean"]))
    csv_export(OUT/"e2e_diagnostics.csv", e2e)
    parameter_rows = []
    for p in (DATA/"models").glob("*/*/*/mean_summary.json"):
        row = read(p)
        parameter_rows.append(dict(system=p.parents[2].name, mode=p.parents[1].name,
                                   seed=int(p.parent.name), component="Stage I",
                                   parameters=row["parameters"], epoch_seconds=row["epoch_seconds_mean"]))
    for p in (DATA/"models").glob("*/*/*/*_summary.json"):
        if p.name in ("mean_summary.json",):
            continue
        row = read(p)
        if "parameters" in row:
            parameter_rows.append(dict(system=p.parents[2].name, mode=p.parents[1].name,
                                       seed=int(p.parent.name), component=p.stem.replace("_summary", ""),
                                       parameters=row["parameters"], epoch_seconds=row["epoch_seconds_mean"]))
    csv_export(OUT/"parameters_and_training_times.csv", parameter_rows)
    unittest = ET.parse(ROOT/"results/phase1/junit.xml").getroot()
    testcases = unittest.findall(".//testcase")
    failures = unittest.findall(".//failure")+unittest.findall(".//error")
    assert len(testcases) == 6 and not failures
    assert len(episodes) == 1120 and len(control) == 112
    assert len({r["seed"] for r in episodes}) == 10
    assert all(r["completed_steps"] == r["planned_steps"] for r in episodes)
    assert all(r["solver_setup_count"] == 1 for r in timings)
    assert all(p["num_threads"] == 1 for r in timings for p in r["threadpool_info"])

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "pdf.fonttype": 42, "axes.grid": True, "grid.alpha": 0.18})
    palette = {"CC-KMPC": "#275D81", "CC-KMPC-without-OOD": "#69A3C1",
               "Det-KMPC": "#7C7F83", "Det-KMPC+Filter": "#C18B4A",
               "Tube-KMPC": "#59865D", "ESO-KMPC": "#9B6B91", "DKUC": "#B85A50"}
    fig, axs = plt.subplots(2, 2, figsize=(7.0, 4.8), constrained_layout=True)
    for col, system in enumerate(("duffing", "pendulum")):
        for method, color in palette.items():
            rows = sorted([r for r in control if r["system"] == system
                           and r["mode"] == "control-lifted" and r["method"] == method],
                          key=lambda r: r["noise_multiplier"])
            xs = [r["noise_multiplier"] for r in rows]
            axs[0, col].plot(xs, [r["violation_pct_mean"] for r in rows], "o-", color=color,
                             markersize=3, label=method)
            axs[1, col].plot(xs, [r["rmse_mean"] for r in rows], "o-", color=color, markersize=3)
        axs[0, col].set_title(system.capitalize()+" / Control-Lifted")
        axs[0, col].set_ylabel("Violated steps (%)")
        axs[1, col].set_ylabel("Tracking RMSE")
        axs[1, col].set_xlabel("Process-noise standard-deviation multiplier")
    handles, labels = axs[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=4, fontsize=6.5)
    fig.savefig(OUT/"q2_q3_control.pdf", bbox_inches="tight")
    fig.savefig(OUT/"q2_q3_control.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.6), constrained_layout=True)
    methods = ("JacBlock", "DiagCov", "BB-Chol", "ConstCov", "E2E-NLL", "DK-Ensemble")
    for ax, system in zip(axs, ("duffing", "pendulum")):
        values = []
        for method in methods:
            rows = [r for r in representation if r["system"] == system
                    and r["mode"] == "control-lifted" and r["method"] == method and r["horizon"] == 10]
            values.append(np.mean([r["physical_picp95"] for r in rows]))
        ax.bar(np.arange(len(methods)), 100*np.asarray(values), color="#628AA5")
        ax.axhline(95, color="#7E5734", linestyle="--", linewidth=1)
        ax.set_xticks(np.arange(len(methods)), methods, rotation=40, ha="right", fontsize=7)
        ax.set_ylim(0, 101)
        ax.set_ylabel("Physical PICP95 at step 10 (%)")
        ax.set_title(system.capitalize())
    fig.savefig(OUT/"q1_calibration.pdf", bbox_inches="tight")
    fig.savefig(OUT/"q1_calibration.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    fig, axs = plt.subplots(1, 2, figsize=(7, 2.6), constrained_layout=True)
    for ax, system in zip(axs, ("duffing", "pendulum")):
        with np.load(DATA/"diagnostics"/(system+"_control-lifted")/"dare_trajectories.npz") as saved:
            keys = [k for k in saved if k.startswith("11_") and not k.endswith("_H1")]
            for key in keys:
                values = np.linalg.norm(saved[key], axis=-1)
                ax.semilogy(np.arange(len(values))*cfg["systems"][system]["dt"],
                            np.maximum(values, 1e-14), label=key.split("_")[1])
        ax.set_title(system.capitalize()+" / model seed 11")
        ax.set_ylabel("Physical state norm")
        ax.set_xlabel("Time (s)")
        ax.legend()
    fig.savefig(OUT/"q1_dare_trajectories.pdf", bbox_inches="tight")
    fig.savefig(OUT/"q1_dare_trajectories.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    with np.load(DATA/"ood_covariance_monitor.npz") as saved:
        fig, axs = plt.subplots(1, 2, figsize=(7, 2.5), constrained_layout=True)
        for ax, system in zip(axs, ("duffing", "pendulum")):
            for multiplier, color in ((1, "#829396"), (3, "#275D81")):
                values = saved["%s_%gx" % (system, multiplier)]
                avg, sd = values.mean(0), values.std(0)
                time = np.arange(values.shape[1])*cfg["systems"][system]["dt"]
                ax.plot(time, avg, color=color, label="%dx" % multiplier)
                ax.fill_between(time, np.maximum(avg-sd, 0), avg+sd, color=color, alpha=0.15)
            truth = 8*cfg["systems"][system]["train_sigma"]**2
            ax.axhline(truth, color="#7E5734", linestyle="--", label="True excess at 3x")
            ax.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
            ax.set_title(system.capitalize())
            ax.set_xlabel("Time (s)")
            ax.set_ylabel("Mean diagonal excess variance")
            ax.legend(fontsize=6)
        fig.savefig(OUT/"q3_ood_covariance.pdf", bbox_inches="tight")
        fig.savefig(OUT/"q3_ood_covariance.png", dpi=220, bbox_inches="tight")
        plt.close(fig)

    lines = [
        "# Phase 1 与 Phase 2 审阅报告",
        "",
        "结果来自指定 SSH 服务器。范围为两个标量系统的原型验证，以及 Panda 接口与采集预检。正式 50 种子实验待用户审阅。",
        "",
        "## 配置与复现",
        "",
        "- 数学来源为 inputs/source.tex，其 SHA256 记录在 manifest_phase2.json。",
        "- 用户五项设计调整记录于 configs/history 和 configs/initial.yaml。Panda 使用重力补偿后物理力矩，门控为 [0.5,2]，Duffing k3=4。",
        "- 每系统训练/验证/测试为 80/20/20 条独立轨迹，每条最多 200 步。倒立摆训练集有 28 条达到工作域边界后提前终止，已保存 valid mask 和终止计数，未对状态裁剪。",
        "- 每个系统、模式训练 5 个独立 Stage I 成员以构建 ensemble。JacBlock、DiagCov、BB-Chol、ConstCov 和 E2E 使用预声明的 3 个训练种子 11/23/37。",
        "- 闭环使用预声明的模型种子 11，各条件均使用 1001–1010 共 10 个独立噪声实现。模型未按测试表现挑选。",
        "- 数组仅存压缩 NPZ，checkpoint 仅存验证最优模型。正式闭环结果共 1120 个 episode，每个组合均保留逐种子指标，轨迹存代表种子，OOD 曲线另存全部 10 种子的压缩摘要。",
        "",
        "## Phase 1 数学测试",
        "",
        "五项必测全部通过，额外 Panda 重力补偿测试通过，共 6/6。日志见 results/phase1/tests.log 和 junit.xml。",
        "",
        "| 检查 | 最大误差或结果 |",
        "|---|---|",
        "| 解析 Jacobian 对差分/自动微分/NumPy | 9.15e-12 |",
        "| 解耦 NLL 对完整矩阵逆 | 7.11e-15 |",
        "| H=1 增益恒等式 | 0，物理闭环谱半径 0.88779 |",
        "| 离线凝聚对显式展开的最优解 | 0，另经独立 SciPy 优化器核验 |",
        "| OOD 特征值与软约束/输入可行性 | 24 个极端随机 QP、在线控制及硬滤波可行/不可行检测通过 |",
        "| Panda 零补偿后力矩平衡 | 三个静止姿态保持，运动状态保留科氏项 |",
        "",
        "OSQP 初轮出现迭代上限。随后仅做等价目标/变量单位转换和同一问题的 ADMM rho 重试，未改变物理目标、约束、权重或容差。初轮结果保留于 numerical_revision0，最终表使用修订后完整复跑结果。",
        "",
        "## 倒立摆任务配平",
        "",
        "18 组任务在独立验证种子 3001–3010 上扫描，完整记录见 task_validation.json。",
        "",
        "选定参考幅值 %.3f rad、力矩界 %.1f N m、H=%d、标称 sigma=%.3f，验证集近边界越界率 %.2f%%。近边界指 abs(reference angle)>=0.9*0.35 rad。此配置仍为 Phase 2 暂定值，Phase 3 锁定需审阅。" %
        (selected["amplitude"], selected["torque"], selected["horizon"], selected["sigma"],
         selected["near_boundary_violation_pct"]),
        "",
        "## Q2–Q3 关键闭环指标",
        "",
        "以下为 Control-Lifted，RMSE 计算于物理角度和角速度。合成 RMSE 对不同物理量未作无量纲加权，比较保持相同定义。",
        "",
        "| 系统 | 噪声倍数 | 方法 | 总 RMSE | 内部 RMSE | 总越界率 % | 近边界越界率 % | 失败 episode |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for system in ("duffing", "pendulum"):
        for multiplier in (1, 3):
            for method in ("Det-KMPC", "Det-KMPC+Filter", "CC-KMPC-without-OOD", "CC-KMPC",
                           "DKUC", "Tube-KMPC", "ESO-KMPC"):
                r = next(r for r in control if r["system"] == system and r["mode"] == "control-lifted"
                         and r["noise_multiplier"] == multiplier and r["method"] == method)
                lines.append("| %s | %gx | %s | %s | %s | %s | %s | %d |" %
                             (system, multiplier, method, format_value(r["rmse_mean"]),
                              format_value(r["interior_rmse_mean"]),
                              format_value(r["violation_pct_mean"], 2),
                              format_value(r["near_boundary_violation_pct_mean"], 2), r["failed_episodes"]))
    lines += [
        "",
        "全部 Bilinear 与 Control-Lifted 的结果和标准差见 control_summary.csv，原始种子见 control_all_seeds.csv。若有未完成 episode，指标按完成步计算并单列失败，不能将其视为完整安全率。",
        "",
        "一步滤波首先求解正文附录规定的硬收紧约束 QP。若 OSQP 判定原始不可行，则显式进入相同目标、相同松弛权重的软恢复；所有恢复步单独计数。该扩展仅用于保持原型完整运行，恢复步不具有硬滤波可行性保证，不能省略后称为纯硬安全滤波结果。初版软滤波指标已归档于 numerical_revision2，最终表已复跑替换。",
        "",
        "| 系统 | 模式 | 噪声 | 硬滤波不可行/恢复步占比 % |",
        "|---|---|---|---|",
    ]
    for row in control:
        if row["method"] == "Det-KMPC+Filter" and row["noise_multiplier"] in (1, 3):
            lines.append("| %s | %s | %gx | %.2f |" %
                         (row["system"], row["mode"], row["noise_multiplier"],
                          row["hard_filter_infeasible_pct_mean"]))
    lines += [
        "",
        "## Q1 表征校准",
        "",
        "以下为 Control-Lifted 的第 10 步开环测试，头部消融使用相同冻结的 Stage I。均值是 3 个训练种子的平均，ensemble 为 5 个独立成员的物理预测分布。ensemble 的协方差仅来自成员分歧，并加 1e-10 数值下界。",
        "",
        "| 系统 | 方法 | 物理 RMSE | 物理 Gaussian NLL | 物理 PICP95 % |",
        "|---|---|---|---|---|",
    ]
    for system in ("duffing", "pendulum"):
        for method in methods:
            rows = [r for r in representation if r["system"] == system and r["mode"] == "control-lifted"
                    and r["method"] == method and r["horizon"] == 10]
            lines.append("| %s | %s | %.4f | %.3f | %.2f |" %
                         (system, method, np.mean([r["rmse"] for r in rows]),
                          np.mean([r["physical_nll"] for r in rows]),
                          100*np.mean([r["physical_picp95"] for r in rows])))
    lines += [
        "",
        "E2E/e2e_epochs.json 每个 epoch 记录 NLL 和梯度，每 5 个 epoch 及最后一个 epoch 采样隐空间范数、平均坐标方差和物理多步 RMSE。该诊断 RMSE 汇总固定验证轨迹的第 1–10 步，Q1 表中的 horizon=10 则单独评价第 10 步。起点/选中 checkpoint 对照见 e2e_diagnostics.csv。",
        "",
        "模型参数量和单 epoch 训练时长见 parameters_and_training_times.csv，训练为 CPU 多线程环境，控制时延另行单线程测量。",
        "",
    ]
    for system in ("duffing", "pendulum"):
        rows = [r for r in e2e if r["system"] == system]
        lines.append("%s 的 E2E 隐状态范数跨两种模式、三个训练种子的均值为 %.4f → %.4f，物理多步 RMSE 为 %.4f → %.4f。记录的隐坐标平均方差未在所有组合中一致趋零，不将范数收缩直接判为完整方差塌缩。" %
                     (system, np.mean([r["initial_latent_norm"] for r in rows]),
                      np.mean([r["final_latent_norm"] for r in rows]),
                      np.mean([r["initial_rmse"] for r in rows]),
                      np.mean([r["final_rmse"] for r in rows])))
        lines.append("")
    lines += ["## 终端稳定化与曲率", ""]
    long_horizon = [r for r in dare if r["horizon"] != 1]
    manifold = [r for r in long_horizon if r["terminal"] == "manifold"]
    full = [r for r in long_horizon if r["terminal"] == "full"]
    lines += [
        "Manifold DARE 的 %d 个组合中，%d 个成功且重编码谱半径小于 1。Full-Dim DARE 的 %d 个组合中，%d 个重编码谱半径大于等于 1，%d 个未能求解。" %
        (len(manifold), sum(r.get("success", False) and r["radius"] < 1 for r in manifold),
         len(full), sum(r.get("success", False) and r["radius"] >= 1 for r in full),
         sum(not r.get("success", False) for r in full)),
        "",
        "完整逐种子谱半径与轨迹终值见 dare.csv。存在 Full-Dim DARE 稳定的组合，已照常保留。曲率审计对固定学习表示的嵌套坐标 h=4/8/12/22 计算放大与切平面预测，尚非分别重新训练各 h 的正式容量实验。",
        "",
    ]
    for system in ("duffing", "pendulum"):
        rows = [r for r in curvature if r["system"] == system and r["mode"] == "control-lifted"]
        amplification = [np.mean([r["amplification"] for r in rows if r["h"] == h and r["sigma"] == 0.01])
                         for h in (4, 22)]
        sigmas = sorted({r["sigma"] for r in rows})
        moments = [np.mean([r["off_manifold_second_moment"] for r in rows
                            if r["h"] == 22 and r["sigma"] == sigma]) for sigma in sigmas]
        exponent = np.polyfit(np.log(sigmas), np.log(moments), 1)[0]
        lines.append("%s 的 Control-Lifted 固定表示在 sigma=0.01 时，平均二阶矩放大因子从 h=4 的 %.3f 增至 h=22 的 %.3f；h=22 的切平面余项二阶矩随 sigma 的对数拟合斜率为 %.3f。该斜率用于核验 O(sigma^4) 小噪声余项，原始点值见 curvature.csv。" %
                     (system, amplification[0], amplification[1], exponent))
        lines.append("")
    lines += [
        "## 单线程时延",
        "",
        "以下为训练、并行评估和敏感性计算结束后，独立串行重放的完整控制步，包含编码、OOD、滚动收紧、QP 更新/求解和恢复。植物积分和参考生成在计时外。每组合预热 25 步，记录 300 步。CPU 为 Core Ultra 9 285K，所有 BLAS/OpenMP/PyTorch 线程池为 1。",
        "",
        "| 系统 | 模式 | 方法 | 均值 ± 标准差 ms | P95 ms |",
        "|---|---|---|---|---|",
    ]
    for r in timings:
        if r["method"] == "CC-KMPC":
            t = r["complete_step_ms"]
            lines.append("| %s | %s | %s | %.3f ± %.3f | %.3f |" %
                         (r["system"], r["mode"], r["method"], t["mean"], t["std"], t["p95"]))
    lines += [
        "",
        "这些数字是两个标量原型系统的标称工作负载时延，不能外推为 Panda 的 sub-2 ms 结论。全部基线时延与 QP 子段见 timing.csv。高噪声重试和困难状态的实际耗时保存在 episode 日志和代表轨迹中。",
        "",
        "## 基线、敏感性与待审阅事项",
        "",
        "- DKUC 是单独训练的线性受控深度 Koopman，头部容量、数据和物理代价与主方法一致。Tube 和 ESO 在相同验证种子上各扫 4 个候选值，选择规则和所有候选结果记录于 baseline_tuning_candidates.json。",
        "- Tube 是验证残差经验包络的固定物理闭环管，不将其称为已证明的真实最坏情形扰动集。ESO 使用因果一步残差滤波，当前实现为复现级基线，尚未对齐外部作者官方代码。",
        "- 敏感性每配置使用同样的 10 个种子和 2x 噪声，包含 H、风险、EWMA 与 Gaussian/Cantelli。记录见 sensitivity.csv。部分短时域/高噪声场景若发散或求解失败，会保留失败数。",
        "- Duffing 的主要用途是表征和曲率。当前控制场景可能没有安全墙激活，不能用零越界证明安全优势。",
        "- Panda 已完成零力矩重力补偿、科氏耦合与 Eight/Star 平滑探索采集预检，尚未运行高维全量闭环。",
        "- 所有实验结果应按实测接受，包括跟踪退化、覆盖率不足、保守 tube 或 E2E 收缩。进入 Phase 3 前审阅数据覆盖、Bilinear 的任务稳定性、内部 RMSE 代价和高噪声余量。",
    ]
    nominal_det = next(r for r in control if r["system"] == "pendulum" and r["mode"] == "control-lifted"
                       and r["method"] == "Det-KMPC" and r["noise_multiplier"] == 1)
    nominal_cc = next(r for r in control if r["system"] == "pendulum" and r["mode"] == "control-lifted"
                      and r["method"] == "CC-KMPC" and r["noise_multiplier"] == 1)
    lines += [
        "",
        "## 审阅时需要明确的结果限制",
        "",
        "倒立摆 Control-Lifted 标称 CC 的总 RMSE 相对 Det 增加 %.1f%%，内部 RMSE 增加 %.1f%%。安全收益伴随可测的跟踪代价，当前数据不支持“内部跟踪几乎无退化”的强表述。" %
        (100*(nominal_cc["rmse_mean"]/nominal_det["rmse_mean"]-1),
         100*(nominal_cc["interior_rmse_mean"]/nominal_det["interior_rmse_mean"]-1)),
        "",
        "部分方法在大噪声下离开训练域，相关比例已列在 control_summary.csv 的 outside_training_domain_pct 列。这些轨迹不支持稿件中依赖留在紧集内的局部稳定性保证。",
        "",
        "Panda 还实现了贴近逐轴安全边界的平滑关节轨迹采集，Eight、Star、boundary 三条短程预检均完成 100 步且未离域。高维训练与 50 种子测试仍属于 Phase 3。",
    ]
    (OUT/"PHASE1_PHASE2_REPORT.md").write_text("\n".join(lines)+"\n")
    # Prototype table entries use the same JSON-derived values as the report.
    table = ["% Phase 2 prototype, 10 paired noise seeds. Not final paper numbers.",
             r"\begin{tabular}{llrrr}", r"\toprule",
             r"System & Method & RMSE & Viol. (\%) & Interior RMSE \\", r"\midrule"]
    for r in control:
        if r["mode"] == "control-lifted" and r["noise_multiplier"] == 1:
            table.append("%s & %s & %.4f & %.2f & %.4f \\\\" %
                         (r["system"], r["method"], r["rmse_mean"],
                          r["violation_pct_mean"], r["interior_rmse_mean"]))
    table += [r"\bottomrule", r"\end{tabular}"]
    (OUT/"prototype_control_table.tex").write_text("\n".join(table)+"\n")
    write_json(OUT/"verification.json",
               dict(tests_passed=6, closed_loop_episodes=len(episodes),
                    failed_episodes=sum(r["failed"] for r in episodes),
                    hard_filter_infeasible_steps=sum(r.get("hard_filter_infeasible_steps", 0) for r in episodes),
                    expected_conditions=112, per_condition_seeds=10,
                    total_model_checkpoints=len(list((DATA/"models").rglob("*.pt"))),
                    phase3_started=False))
    print("REPORT", OUT/"PHASE1_PHASE2_REPORT.md")


if __name__ == "__main__":
    main()
