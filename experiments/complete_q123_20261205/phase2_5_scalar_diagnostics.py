"""Read existing Phase 2 logs and representative traces; never simulate anew."""

import csv
import json
from pathlib import Path
import numpy as np
from models import NumpyModel
from training import load_mean

ROOT = Path(__file__).resolve().parent
DATA = ROOT/"results/phase2_v2"
OUT = ROOT/"reports/phase2_5"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    with (ROOT/"reports/phase2/control_summary.csv").open() as stream:
        original = list(csv.DictReader(stream))
    rows = [r for r in original if r["system"] == "pendulum" and r["mode"] == "bilinear"]
    with (OUT/"pendulum_bilinear_complete.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, list(rows[0])); writer.writeheader(); writer.writerows(rows)
    candidates = json.loads((DATA/"baseline_tuning_candidates.json").read_text())
    selected = json.loads((DATA/"baseline_tuning.json").read_text())
    interior = []
    for mode in ("bilinear", "control-lifted"):
        for path in (DATA/"traces/pendulum"/mode).glob("*.npz"):
            method, multiplier = path.stem.rsplit("_", 1)
            with np.load(path) as saved:
                error = saved["states"][1:]-saved["reference"][1:]
                angle = np.abs(saved["reference"][1:, 0])
                current = angle <= 0.7*0.35
                windows = np.lib.stride_tricks.sliding_window_view(angle, 8)
                pure = np.zeros(len(angle), dtype=bool)
                pure[:len(windows)] = windows.max(-1) <= 0.7*0.35
                for name, mask in (("current_abs_ref_le_0.245", current),
                                   ("current_and_next_7_abs_ref_le_0.245", pure)):
                    interior.append(dict(mode=mode, method=method, noise_multiplier=float(multiplier[:-1]),
                        seed=1001, scope="saved representative seed only; no resimulation",
                        mask=name, steps=int(mask.sum()), rmse=float(np.sqrt(np.mean(error[mask]**2))),
                        angle_rmse=float(np.sqrt(np.mean(error[mask, 0]**2))),
                        velocity_rmse=float(np.sqrt(np.mean(error[mask, 1]**2)))))
    (OUT/"pure_interior_saved_seed.json").write_text(json.dumps(interior, indent=2))
    input_audit = []
    for mode in ("bilinear", "control-lifted"):
        model = NumpyModel(load_mean(DATA/"models/pendulum"/mode/"11/mean.pt"))
        for multiplier in (1, 3):
            with np.load(DATA/"traces/pendulum"/mode/("Det-KMPC+Filter_%dx.npz" % multiplier)) as saved:
                x = saved["states"][:-1]
                z = model.lift(x)
                coupling = model.coupling(z)[:, :2, 0]
                if mode == "control-lifted":
                    coupling = coupling*model.gains(x)
                error = saved["states"][1:]-model.predict(z, saved["controls"])[:, :2]
                input_audit.append(dict(mode=mode, multiplier=multiplier, seed=1001,
                      velocity_input_sensitivity_min=float(coupling[:, 1].min()),
                      velocity_input_sensitivity_max=float(coupling[:, 1].max()),
                      nonpositive_velocity_input_sensitivity_pct=100*float((coupling[:, 1] <= 0).mean()),
                      logged_step_rmse=float(np.sqrt(np.mean(error**2)))))
    (OUT/"bilinear_saved_trace_input_audit.json").write_text(json.dumps(input_audit, indent=2))
    lines = ["# Phase 2 既有日志补充诊断", "", "以下不重跑任何标量闭环。", "",
             "## 倒立摆 Bilinear 全部条件", "",
             "| 倍率 | 方法 | RMSE ± SD | 内部 RMSE | 越界 % | 近边界 % | 最大越界均值 | 饱和 % | 离域 % | 硬滤波不可行 % |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append("| %s | %s | %.4f ± %.4f | %.4f | %.3f | %.2f | %.4f | %.2f | %.3f | %.3f |" %
                     (r["noise_multiplier"], r["method"], *[float(r[k]) for k in
                      ("rmse_mean", "rmse_std", "interior_rmse_mean", "violation_pct_mean",
                       "near_boundary_violation_pct_mean", "max_violation_mean", "saturation_pct_mean",
                       "outside_training_domain_pct_mean", "hard_filter_infeasible_pct_mean")]))
    lines += ["", "全部 28 个条件均为 10 个种子，失败数为 0；所有原始列与标准差另存 pendulum_bilinear_complete.csv。",
              "", "Bilinear 的高滤波不可行率伴随更高饱和、跟踪误差和离域率。一步滤波只修正当前输入，无法挽回已进入有限输入不可达的一步安全区域；Bilinear 的状态相关耦合及冻结滚动误差也可能放大该现象。现有汇总不能分离模型结构、误差与闭环访问状态分布的因果贡献，不能把差异归结为单一原因。", "",
              "代表种子 1001 的 3x 滤波轨迹中，Bilinear 的速度输入敏感度范围为 [%.5f,%.5f]，其中 %.2f%% 的步为非正；Control-Lifted 对应范围 [%.5f,%.5f]，非正比例 %.2f%%。Bilinear 的状态相关输入映射在域外反号，提供了额外的失效线索；该单种子观察不构成全部平均差异的因果分解。" %
              tuple(v for mode in ("bilinear", "control-lifted") for r in input_audit if r["mode"] == mode and r["multiplier"] == 3
                    for v in (r["velocity_input_sensitivity_min"], r["velocity_input_sensitivity_max"], r["nonpositive_velocity_input_sensitivity_pct"])),
              "", "## 基线四候选验证表", "",
              "| 系统 | 方法 | 参数 | 值 | RMSE | 越界 % | 失败 | 选中 |", "|---|---|---|---|---|---|---|---|"]
    for r in candidates:
        chosen = selected[r["system"]][r["parameter"]] == r["value"]
        lines.append("| %s | %s | %s | %g | %.6f | %.3f | %d | %s |" %
                     (r["system"], r["method"], r["parameter"], r["value"], r["rmse"],
                      r["violation_pct"], r["failures"], "yes" if chosen else ""))
    lines += ["", "两方法每系统均为 4 候选 × 相同验证种子 3001–3010 × 400 步，数据、代价和安全界相同。先在无失败且越界≤5%的候选中选 RMSE 最低者；若均未达标，则按失败数、越界、RMSE 依次排序。倒立摆 ESO 所有候选均未达 5%，故选择越界最低的 gain=0.2，其 RMSE 并非最低。Tube 选 quantile=0.99，仍明显保守。该公平性限于已声明四候选预算，不声称穷尽全局最优或等同官方实现。", "",
              "## 纯内部区诊断", "", "仅有代表种子 1001 的完整轨迹，无法从已保存的十种子汇总重建新的条件 RMSE。下表如实仅报告该种子；正式阶段将为所有种子在线累计同一指标。筛选当前及后续 7 个参考点均满足 abs(theta_ref)≤0.245 rad，以避开 H=8 的边界过渡。", "",
              "| 模式 | 倍率 | 方法 | 样本步 | 纯内部 RMSE | 角度 RMSE | 速度 RMSE |", "|---|---|---|---|---|---|---|"]
    for r in interior:
        if r["mask"].startswith("current_and") and r["noise_multiplier"] in (1, 3):
            lines.append("| %s | %gx | %s | %d | %.5f | %.5f | %.5f |" %
                         (r["mode"], r["noise_multiplier"], r["method"], r["steps"],
                          r["rmse"], r["angle_rmse"], r["velocity_rmse"]))
    for mode in ("bilinear", "control-lifted"):
        chosen = {r["method"]: r for r in interior if r["mode"] == mode and r["noise_multiplier"] == 1
                  and r["mask"].startswith("current_and")}
        change = 100*(chosen["CC-KMPC"]["rmse"]/chosen["Det-KMPC"]["rmse"]-1)
        lines += ["", "%s 在该代表种子的标称纯内部区，CC 对 Det 的 RMSE 变化为 %+.2f%%。该结果不能直接当作十种子结论。" % (mode, change)]
    (OUT/"SCALAR_DIAGNOSTICS.md").write_text("\n".join(lines)+"\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
