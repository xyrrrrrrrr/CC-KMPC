"""Build the final review report from completed experiment exports."""

from pathlib import Path
import csv
import json
import statistics

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "reports/phase4"
TUBE = ROOT / "results/panda_finite_horizon_tube"


def csv_rows(name):
    with (OUT / name).open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def table(headers, rows):
    lines = [headers, ["---"] * len(headers), *rows]
    return "\n".join("| " + " | ".join(map(str, row)) + " |" for row in lines)


def number(value):
    return f"{float(value):.6g}" if value not in (None, "") else "—"


def fields(rows, keys, numeric=()):
    return [[number(row.get(k)) if k in numeric else row.get(k, "—") for k in keys] for row in rows]


def locked_details():
    protocol = json.loads((OUT / "protocol_complete.json").read_text())
    scalar, panda = protocol["scalar"], protocol["panda"]
    systems = [(scalar["systems"]["duffing"], scalar), (scalar["systems"]["pendulum"], scalar),
               (panda["systems"]["franka"], panda)]
    rows = []
    for label, key in (("物理输入限幅", "input_limits"), ("物理 Q 对角", "q_diagonal"),
                       ("物理 R 对角", "r_diagonal"), ("OOD 特征值上限", "ood_eigenvalue_cap")):
        rows.append([label, *[str(system[key]) for system, _ in systems]])
    rows.append(["安全集（低界，高界）", "Q1，无闭环安全集",
                 str([systems[1][0]["safe_low"], systems[1][0]["safe_high"]]),
                 "见下方 Eight / Star 逐轴表"])
    rows.append(["训练／验证／测试轨迹数 × 单轨迹最大步数",
                 *[("/".join(str(system["trajectories"][k]) for k in ("train", "validation", "test"))
                    + " × " + str(system["trajectory_steps"])) for system, _ in systems]])
    rows.append(["高斯球截断（标准正态抽样单位）", "3√2", "3√2", "3√14"])
    rows.append(["实际噪声半径 / σ（截断方差修正后）", "4.24499907", "4.24499907", "11.22497216"])
    for label, key in (("协方差头宽度", "covariance_hidden"), ("门控网络宽度", "gate_hidden"),
                       ("方差下限", "variance_floors"), ("批大小", "batch_size"),
                       ("Adam 学习率（Stage I / II）", "learning_rates")):
        rows.append([label, *[str(config["training"][key]) for _, config in systems]])
    axes = []
    for j in range(14):
        axes.append([f"q{j+1} − home" if j < 7 else f"dq{j-6}",
                     *[str([panda["selected_tasks"][t][k][j] for k in ("safe_low", "safe_high")])
                       for t in ("eight", "star")]])
    return [table(["参数", "Duffing", "倒立摆", "Panda"], rows),
            "Panda Stage I 学习率按模型设置。Control-Lifted 与线性为 0.001，Bilinear 为 0.0001。",
            table(["Panda 坐标", "Eight 安全区间", "Star 安全区间"], axes)]


def build_report():
    complete = json.loads((TUBE / "completed.json").read_text())
    assert complete["episodes"] == 400
    verify = json.loads((OUT / "verification.json").read_text())
    representation = csv_rows("representation.csv")
    grouped = {}
    for row in representation:
        key = tuple(row[k] for k in ("system", "mode", "method", "horizon"))
        grouped.setdefault(key, []).append(row)
    q1 = []
    for key, rows in sorted(grouped.items()):
        metrics = ["rmse", "physical_nll", "physical_picp95"]
        q1.append([*key, len(rows), *[number(statistics.mean(float(r[k]) for r in rows)) for k in metrics]])
    pieces = ["# Phase 3–4 最终审阅报告",
              "Phase 3 和 Phase 4 已完成。有限时域 Tube 追加了 400 条配对轨迹，每个任务与噪声倍率各 50 个种子。",
              "倒立摆 Stage I/II 均使用 1× 数据。Panda Stage I 共享多尺度采集数据，Stage II 与标称经验管仅使用 1× 数据。Panda 公共松弛权重在独立验证种子 3201 上选定。闭环指标按已完成轨迹前缀计算，并并列报告失败数。",
              "## Q1 表征与校准", table(["系统", "模式", "方法", "步长", "模型数", "物理 RMSE", "物理 NLL", "PICP95（比例）"], q1)]
    for name in ("dare.csv", "duffing_independent_dimension_audit.csv", "e2e_latent_and_physical_diagnostics.csv",
                 "parameters_and_training_times.csv"):
        pieces.append(f"- [{name}]({name})")
    pieces.append("## Q2–Q3 安全、跟踪与噪声扫描")
    keys = ["mode", "noise_multiplier", "method", "seeds", "failed", "rmse_mean", "violation_pct_mean",
            "standard_interior_angle_rmse_mean", "deep_interior_angle_rmse_mean", "outside_training_domain_pct_mean"]
    pieces.extend(["### 倒立摆", table(["模式", "噪声倍数", "方法", "种子", "失败", "RMSE", "越界率 %", "标准内部角度 RMSE", "深内部角度 RMSE", "离域率 %"],
                     fields(csv_rows("pendulum_summary.csv"), keys, keys[5:]))])
    keys = ["mode", "task", "noise_multiplier", "method", "seeds", "failed", "angle_rmse_mean", "velocity_rmse_mean",
                    "violation_pct_mean", "midpoint_guard_steps_mean", "hard_filter_fallback_steps_mean",
                    "angle_rmse_std", "velocity_rmse_std", "violation_pct_std"]
    rows = csv_rows("panda_summary.csv") + csv_rows("panda_finite_horizon_tube_summary.csv")
    pieces.extend(["### Panda", table(["模式", "任务", "噪声倍数", "方法", "种子", "失败", "角度 RMSE", "速度 RMSE",
                   "越界率 %", "平均中点保护步", "平均滤波恢复步", "角度 RMSE 标准差",
                   "速度 RMSE 标准差", "越界率标准差"], fields(rows, keys, keys[6:]))])
    formal_tube = {(r["task"], float(r["noise_multiplier"]), int(r["seed"])): r
                   for r in csv_rows("franka_all_seeds.csv")
                   if r["mode"] == "control-lifted" and r["method"] == "Tube-KMPC"}
    with (TUBE / "control_all_seeds.csv").open(encoding="utf-8", newline="") as source:
        finite_rows = list(csv.DictReader(source))
    paired = {}
    for row in finite_rows:
        condition = row["task"], float(row["noise_multiplier"])
        other = formal_tube[(*condition, int(row["seed"]))]
        if int(row["completed_steps"]) == int(other["completed_steps"]) == 1000:
            differences = tuple(float(row[k]) - float(other[k])
                                for k in ("angle_rmse", "velocity_rmse", "violation_pct"))
            paired.setdefault(condition, []).append(differences)
    pieces.extend(["### 两种 Tube 的配对差异",
        "表中差异为有限时域管减去原固定管，仅统计两者均完赛的同种子配对。所有失败数见上表。",
        table(["任务", "噪声倍数", "完赛配对", "角度 RMSE 差", "速度 RMSE 差", "越界率差（百分点）"],
              [[*condition, len(values), *[number(statistics.mean(col)) for col in zip(*values)]]
               for condition, values in sorted(paired.items())])])
    validation = json.loads((TUBE / "validation_candidates.json").read_text())
    selected = json.loads((TUBE / "selected.json").read_text())
    pieces.extend(["### 有限时域 Tube 选参",
        "每个预测步使用从当前状态起累计到该步的逐轴经验裕度。所有候选共享标称残差数据与原有线性模型、控制器权重及求解配置。",
        table(["任务", "分位数", "综合 RMSE", "越界率 %", "失败", "最大裕度／半宽", "选定"],
              [[*fields([r], ["task", "quantile", "rmse", "violation_pct", "failures", "max_wall_halfwidth_fraction"],
                        ["rmse", "violation_pct", "max_wall_halfwidth_fraction"])[0],
                "是" if selected[r["task"]]["quantile"] == r["quantile"] else ""] for r in validation])])
    pieces.append("## 单线程耗时（ms）")
    pieces.append("Panda 主实验沿用 Phase 2.6 冻结模型的隔离计时，倒立摆使用 Phase 3 隔离计时。")
    for file, prefix in (("pendulum_timing.csv", ["mode", "method"]),
                         ("panda_frozen_model_timing.csv", ["mode", "task", "noise_multiplier", "method"]),
                         ("panda_finite_horizon_tube_timing.csv", ["task", "noise_multiplier", "method"])):
        rows = csv_rows(file)
        keys = ["mean", "std", "p95", "samples", "qp_mean_ms", "qp_p95_ms"]
        pieces.extend([f"[{file}]({file})", table(prefix + ["均值", "标准差", "P95", "样本数", "QP 均值", "QP P95"],
                                                     fields(rows, prefix + keys, keys))])
    keys = ["mode", "axis", "value", "seeds", "failed_episodes", "rmse", "interior_rmse", "violation_pct", "near_boundary_violation_pct"]
    pieces.extend(["## 倒立摆敏感性扫描（2×）", table(keys, fields(csv_rows("sensitivity_all_settings.csv"), keys, keys[5:]))])
    pieces.append("## 图表清单")
    pieces.append("\n".join(f"- [{p.name}]({p.name})" for p in sorted(OUT.iterdir()) if p.suffix in {".pdf", ".tex", ".csv"}))
    pieces.append("## 最终锁定数值")
    for name in ("sim_specs.tex", "sim_hyperparams.tex"):
        pieces.append(f"[{name}]({name})\n\n```latex\n" + (OUT / name).read_text(encoding="utf-8").rstrip() + "\n```")
    pieces.extend(locked_details())
    pieces.append("完整配置含 Panda 逐轴安全盒、力矩单位、训练预算和全部求解参数。 [protocol_complete.json](protocol_complete.json)")
    pieces.append("## 完整性核验\n\n```json\n" + json.dumps(dict(phase3=verify, finite_tube=complete), indent=2) + "\n```")
    report = OUT / "PHASE3_4_FINAL_REPORT.md"
    pending = report.with_suffix(".tmp")
    pending.write_text("\n\n".join(pieces) + "\n", encoding="utf-8")
    pending.replace(report)


if __name__ == "__main__":
    build_report()
