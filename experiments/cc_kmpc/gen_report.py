"""Render the Chinese diagnostic from the verified CC-KMPC results."""

import argparse
from collections import Counter
import json
from pathlib import Path

LQT, DET, SF = "Unconstrained-LQT", "Det-MPC", "1-Step-SF"
CONST, JAC, SHIFT = "CC-MPC (Const-Cov)", "CC-MPC (JacBlock)", "CC-MPC (JacBlock+Shift)"
MODES = ("bilinear", "control-lifted")
TASKS = ("eight-2A", "eight-2B", "star-2A", "star-2B")


def table(head, rows):
    return "\n".join("| " + " | ".join(map(str, row)) + " |" for row in (head, ("---",)*len(head), *rows))


def metrics(r, *fields, fmt=".6g"):
    return [f"{r[k]:{fmt}}" for k in fields]


def limits(items, fmt=".4g"):
    return f"{min(items):{fmt}}–{max(items):{fmt}}"


def render(root):
    result = json.loads((root/"summary.json").read_text())
    verified = json.loads((root/"verification.json").read_text())
    executed = json.loads((root/"execution.json").read_text())
    geometry = json.loads((root/"scenarios.json").read_text())
    preflight = json.loads((root/"braking_preflight.json").read_text())
    run = {(r["scenario"],r["mode"],r["sigma"],r["variant"]):r for name in ("pendulum_1A","pendulum_1B","franka")
           for r in result[name]}
    pair = {(r["scenario"],r["mode"],r["sigma"],r["variant"],r["baseline"],r["metric"]):r for r in result["paired"]}
    text = [r"""# $H=5$ 机会约束流形 Koopman MPC（CC-KMPC）靶向证伪报告

**路线 A 总体 No-Go。** 协方差进入约束右端后确实改变了闭环安全结果。最明确的收益来自 OOD 物理方差平移。JacBlock 的状态相关结构没有表现出对 Const-Cov 的稳定 Pareto 优势。"""]
    text.append(r"""## 0. 求解器选型、单元测试与场景确认

按工作区中的 `ccmpc_validity_diagnose.txt` 执行。环境有 OSQP 0.6.3 和 Clarabel 0.11.1。采用 **Clarabel 0.11.1** 的直接接口和持久 QP 工作区，单线程、80 次迭代上限，绝对和相对 gap 与可行性容差均为 $10^{-9}$。采用每拍每墙松弛，$\rho_1=10^4,\rho_2=10^5$，求解器内部用 $100s$ 缩放变量。松弛激活按原 QP 单位 $s>10^{-6}$ 计数。`control-lifted` 的凝聚状态映射、状态 Hessian、墙矩阵在初始化时缓存，在线更新输入权重、线性项、盒约束和墙右端。 [实现](source/cc_controller.py) · [求解器清单](solvers.log)

直接读取四组 Det-L2、JacBlock-Diag、同种子的 Const-Cov 和 Step 0 的 $P_{x,\infty},K_{x,\infty}$。本轮重训次数为零。$Q_n,R_n$、初始零输入计划、$K_{\mathrm{anc}}=K_{x,\infty}C$ 和执行限幅沿用已验证设置。倒立摆输入为 $[-8,8]$，Franka 各关节输入为 $[-0.3,0.3]$ rad/s。每组共享参考、初值和过程噪声，倒立摆使用 10001–10100，Franka 使用 26112621–26112630。 [权重路径、哈希与配置](config.json)

| 单元测试 | 通过结果 |
|---|---:|
| 凝聚与显式 rollout 的状态、目标及约束 | 最大误差 $2.487\times10^{-14}$ |
| 状态与输入约束均不活动时的 LQT 首动一致性 | 最大误差 $2.351\times10^{-11}$ |
| control-lifted 离线预计算与逐步展开 | 最大误差 $2.132\times10^{-14}$ |
| Clarabel 与 SciPy SLSQP 独立 QP | 最大误差 $2.513\times10^{-10}$ |
| 强制墙外起点 | 初始松弛 0.017162 / 0.0172991，两模式均第 4 拍进墙 |
| $\kappa$ 及 OOD 正平移严格增大收紧量 | 最小增量 $1.285\times10^{-3}$ |

**6/6 通过。** 状态墙放宽时，LQT 与 QP 的动作等价性测试选在整条计划都未触发输入盒的位置。盒约束活动时，QP 优化整条受限输入序列，原 LQT 逐拍截断其计划。 [pytest 日志](pytest_timing_revision.log)""")
    text.append(
        f"闭环运行 **{verified['episodes']:,} 回合、{verified['steps']:,} 步**，"
        f"20 个进程耗时 {executed['closures_wall_s']:.2f} s。"
        f"按场景回合数为 1A {verified['episode_counts']['1A']:,}、"
        f"1B {verified['episode_counts']['1B']:,}、Franka "
        f"{sum(verified['episode_counts'][task] for task in TASKS):,}，均包含适用的 Pareto 扫描。"
        f"校验了 {verified['compared_noise_sequences']} 条唯一噪声序列及 "
        f"{verified['representative_trajectories_verified']} 条代表轨迹。 [演算校验](verification.json) · [执行日志](run.log)"
    )
    text.append(r"""**场景几何。** 1A 从 $(0,0)$ 开始，参考角在 0–19 拍线性升到 0.295 rad，20–119 拍保持，120–139 拍线性切至 −0.295 rad，140–199 拍保持。全程参考速度为零。1B 从 $(0.14,2.4)$ 开始，参考为原点。两场景墙在 $\pm0.30$ rad 或单上界 $0.30$ rad，归一化右端均为 $0.30/\pi=0.095492965855$。1B 的 1 秒预检扫描 2.0–3.0 rad/s 共 21 个点，未发现一步滤波越界且 Det-MPC 与 JacBlock 五步 MPC 同时安全的速度，故保留 2.4 rad/s。实际最大制动持续到第一次停转时，2.8 rad/s 的峰值约 0.299991 rad，2.85 rad/s 的峰值约 0.306196 rad。 [制动预检](braking_preflight.json) · [最大制动轨迹上界测量](max_braking_bound.json)""")
    walls = []
    for task in TASKS:
        row = geometry[task]
        if task.endswith("2A"):
            indices = row["joints_1based"]
            phys = "、".join(f"J{j} [{lo:.9f}, {hi:.9f}]" for j,lo,hi in zip(indices,row["lower_rad"],row["upper_rad"]))
        else:
            phys = f"沿 {row['peak_axis']} 正负峰，拍号 {row['peak_indices'][0]} / {row['peak_indices'][1]}"
            phys += "，物理右端 [" + ", ".join(f"{val:.9f}" for val in row["physical_gamma_x"]) + "]"
        normalized = "[" + ", ".join(f"{val:.9f}" for val in row["gamma_x"]) + "]"
        walls.append([task.title(),phys,normalized,row["reference_boundary_steps"],row["reference_interior_steps"]])
    text.append(table(("任务","物理墙","归一化右端","边界拍","内部拍"),walls))
    text.append(r"""2B 使用两个峰各自的 PyBullet 雅可比，上峰取正、下峰取负，再用 $\gamma=a^\top q_\mathrm{apex}$ 固定墙。解析雅可比与中心差分误差小于 $3.0\times10^{-11}$。边界段按到任一墙的名义关节空间正交距离不超过 0.02 rad 判定。内部段的参考位于所有墙内侧且距离大于 0.02 rad。2B 越界深度为工作空间切平面的线性投影，单位 m。Eight-2B 有两拍名义参考略超切平面，最大关节空间法向距离 $1.29\times10^{-6}$ rad。

Franka 跑满存档的 **3,000 步 / 60 s**。Eight 的相位扫描为 6.0 rad，整周约需 3,142 步。Star 的顶点间隔 315 步，闭合路径需 3,150 步。存档目标的首尾间距分别为 0.09459 m 和 0.10379 m。 [墙矩阵、峰值关节和参考周期](scenarios.json)""")
    text.append(r"""## 1. 倒立摆场景 1A（边界贴行跟踪，100 paired seeds, $\kappa=1.6449$）

LQT 与 Det-MPC 的 $\kappa=0$。最大越界的 Mean/P95 先取每回合最大正深度，再按种子汇总。""")
    rows = [
        [r["mode"],r["sigma"],r["variant"],*metrics(r,"step_violation_pct_mean","episode_violation_pct",fmt=".3f"),
         " / ".join(metrics(r,"max_violation_mean","max_violation_p95")), *metrics(r,"rmse_mean","input_cost_mean")]
        for r in result["pendulum_1A"]
    ]
    text.append(table(("模式",r"$\sigma_v$","控制器","步越界率 (%)","回合越界率 (%)","最大越界 (Mean/P95, rad)","角度 RMSE (rad)","输入成本"),rows))
    text.append(r"""**Pareto 扫描。** 下表按 $\kappa=0,1,1.6449,2,2.5$ 顺序列出「步越界率 % / 角度 RMSE rad」。每条曲线的 $\kappa=0$ 共用 Det-MPC。""")
    for group in ("pendulum","franka"):
        scenarios = ("1A",) if group=="pendulum" else ("eight-2A","eight-2B")
        rows = []
        for task in scenarios:
            for mode in MODES if group=="pendulum" else ("control-lifted",):
                for sigma in (.002,.005):
                    points = [r for r in result["pareto"] if (r["scenario"],r["mode"],r["sigma"])==(task,mode,sigma)]
                    base = next(r for r in points if r["variant"]==DET)
                    for variant in (CONST,JAC,SHIFT):
                        sub = sorted((r for r in points if r["variant"]==variant),key=lambda r:r["kappa"])
                        if not sub:
                            continue
                        values = [f"{r['violation_pct']:.3f} / {r['rmse']:.6f}" for r in (base,*sub)]
                        rows.append([task if group=="franka" else mode,sigma,variant,*values])
        block = table(("任务" if group=="franka" else "模式",r"$\sigma_v$","协方差",0,1,1.6449,2,2.5),rows)
        if group=="pendulum":
            text.append(block)
        else:
            franka_pareto = block
    text.append("[1A 汇总 CSV](tables/pendulum_1A.csv) · [倒立摆 Pareto 图](plots/pendulum_pareto.pdf)")
    text.append(r"""## 2. 倒立摆场景 1B（高惯性逼近制动，`H=5` vs `1-Step-SF`，100 paired seeds）""")
    rows = [
        [r["mode"],r["sigma"],r["variant"],*metrics(r,"step_violation_pct_mean","episode_violation_pct",fmt=".3f"),
         " / ".join(metrics(r,"max_violation_mean","max_violation_p95")), *metrics(r,"input_cost_mean","slack_activation_pct_mean")]
        for r in result["pendulum_1B"]
    ]
    text.append(table(("模式",r"$\sigma_v$","控制器","步越界率 (%)","回合越界率 (%)","最大越界 (Mean/P95, rad)","输入成本","松弛激活率 (%)"),rows))
    text.append("[1B 汇总 CSV](tables/pendulum_1B.csv) · [倒立摆角度轨迹图](plots/pendulum_trajectories.pdf)")
    text.append(r"""## 3. Franka 边界激活跟踪（任务 2A 紧关节墙 & 任务 2B 斜向工作空间墙，$\kappa=1.6449$）

最大越界栏为回合最大正深度的均值 / P95。2A 深度单位 rad，2B 深度单位 m。""")
    rows = []
    for r in result["franka"]:
        rows.append([
            r["scenario"].title(),r["mode"],r["sigma"],r["variant"],
            " / ".join(metrics(r,"step_violation_pct_mean","boundary_violation_pct_mean",fmt=".3f")),
            " / ".join(metrics(r,"max_violation_mean","max_violation_p95")),
            *metrics(r,"interior_rmse_mean","rmse_mean","input_cost_mean"),
            f"{r['qp_fail_pct']:.3f}" if r["qp_fail_pct"] is not None else "—",
            f"{r['slack_activation_pct_mean']:.3f}" if r["qp_fail_pct"] is not None else "—",
        ])
    text.append(table(("任务","模式",r"$\sigma_v$","控制器","全程/边界段步越界率 (%)","最大越界 Mean/P95","内部段 RMSE (m)","全程 RMSE (m)","输入成本","QP 失败 (%)","松弛激活 (%)"),rows))
    text.append(r"""**Eight 的 Pareto 扫描。** 下表为 control-lifted 的「边界段越界率 % / 全程末端 RMSE m」。""")
    text.append(franka_pareto)
    text.append("[Franka 汇总 CSV](tables/franka.csv) · [Pareto 点及支配关系](tables/pareto.csv) · [Eight Pareto 图](plots/franka_pareto.pdf) · [Franka 墙深与误差轨迹](plots/franka_wall_trajectories.pdf)")
    text.append(r"""## 4. Franka 串行 CPU 耗时分解（$H=5,n_c=6$，单线程 ms）

每组 20 次预热和 300 次计时。各组件和总耗时均报告 Mean ± SD / P95。一步滤波的总耗时包含底层 LQT，凝聚组装和 QP 求解只含滤波 QP。""")
    def latency(r, key):
        return f"{r[key+'_mean']:.4f} ± {r[key+'_std']:.4f} / {r[key+'_p95']:.4f}"
    text.append(table(("模式","控制器","Rollout+Jac+Cov","QP 组装/更新","QP 求解","总耗时","<5 ms 比例 (%)"),
                      [[r["mode"],r["variant"],latency(r,"rollout"),
                        latency(r,"assembly") if r["variant"]!=LQT else "—",
                        latency(r,"solve") if r["variant"]!=LQT else "—",
                        latency(r,"total"),f"{r['below_5ms_pct']:.2f}"] for r in result["latency"]]))
    text.append("[延迟 CSV](tables/latency.csv) · [单次调用计时](microbenchmark.json)")

    text.append(r"""## 5. 路线 A 终极 Go/No-Go 裁决

连续指标使用逐种子配对差值。倒立摆的双侧符号翻转检验用 65,536 次采样，Franka 枚举 1,024 种符号分配。各场景分别用 Holm 校正，CSV 保留种子配对 bootstrap 区间、未经校正及校正后的 $p$。1B 零噪声回合为相同的确定性重复。 [配对检验](tables/paired.csv)""")
    f_jac = [r for r in result["franka"] if r["variant"]==JAC]
    interior_deltas = [1000*(r["interior_rmse_mean"]-run[r["scenario"],r["mode"],r["sigma"],DET]["interior_rmse_mean"]) for r in f_jac]
    det_high = [run[task,mode,.005,DET]["boundary_violation_pct_mean"] for task in TASKS for mode in MODES]
    jac_high = [run[task,mode,.005,JAC]["boundary_violation_pct_mean"] for task in TASKS for mode in MODES]
    jac_low = [r["boundary_violation_pct_mean"] for r in f_jac if r["sigma"]==.002]
    wins = sum(row["p_holm"] < .05 and row["mean"] < 0 for row in result["paired"]
               if row["scenario"] in TASKS and row["variant"]==JAC and row["baseline"]==DET
               and row["metric"]=="boundary_violation_pct")
    text.append(f"""1. **相对 Det-MPC 的安全收益部分通过。** 1A 的边界段越界在 0.002 档从 12.38%–13.32% 降至 0.29%–0.47%，在 0.005 档仍为 5.41%–5.56%。Franka 0.002 档 JacBlock 为 {limits(jac_low,'.2f')}%。0.005 档 Det-MPC 为 {limits(det_high,'.2f')}%，JacBlock 为 {limits(jac_high,'.2f')}%，仅 {sum(x<5 for x in jac_high)}/8 组低于 5%。对 Det-MPC 的边界越界率，Franka 有 {wins}/16 组通过 Holm 校正。内部段 RMSE 逐组变化绝对值最多 {max(abs(x) for x in interior_deltas):.3f} mm。本轮固定 Q/R，证据覆盖同权重的 Det-MPC 与各收紧对照。""")
    b_rows = [pair["1B",mode,sigma,JAC,SF,"step_violation_pct"] for sigma in (.002,.005) for mode in MODES]
    b_values = "。".join(f"{r['mode']} σ={r['sigma']:g}，{r['mean']:+.2f} pp，校正 p={r['p_holm']:.4g}" for r in b_rows)
    text.append(f"""2. **多步前瞻在含噪下有收益，零噪声预检没有分离。** 1B 的 JacBlock 相对一步滤波的步越界率差为 {b_values}。0.005 档引入 Shift 后，回合越界率降至双模式均 20%，一步滤波为 53% / 54%。该回合指标同时体现五步预测与 OOD 方差平移。""")
    equal_k = [r for r in f_jac if r["scenario"].endswith("2B")]
    const_vs_jac = [r["boundary_violation_pct_mean"]-run[r["scenario"],r["mode"],r["sigma"],CONST]["boundary_violation_pct_mean"]
                    for r in equal_k]
    points = [r for r in result["pareto"] if r["scenario"] in ("eight-2A","eight-2B") and r["nondominated"]]
    counts = Counter(r["variant"] for r in points)
    offdiag = [r["offdiag_std_relative_change_H_pct_mean"] for r in equal_k]
    text.append(rf"""3. **结构化协方差的独占价值未通过。** 2B 在相同 $\kappa$ 下，JacBlock 对 Const-Cov 的边界越界率差为 {limits(const_vs_jac,'.3f')} 个百分点。Eight 的 2A/2B 四个扫描面合计有 {counts[CONST]} 个 Const-Cov、{counts[JAC]} 个 JacBlock 和 {counts[SHIFT]} 个 Shift 点进入双目标非支配集合。JacBlock 在 2B 的五步方向标准差相比将传播物理协方差对角化，平均绝对变化 {limits(offdiag,'.2f')}%。以 Eight-2B、0.005、control-lifted 为例，取扫描中的 $\kappa=2.5$，Const-Cov 和 JacBlock 分别取得 3.33% / 4.23% 的边界越界率及 24.927 / 24.906 mm 的全程 RMSE。""")
    shifted = [run[task,mode,.005,SHIFT] for task in TASKS for mode in MODES]
    max_rmse_increase = 1000*max(row["rmse_mean"]-run[row["scenario"],row["mode"],.005,JAC]["rmse_mean"] for row in shifted)
    shift_rates = [r["boundary_violation_pct_mean"] for r in shifted]
    shift_p = [pair[r["scenario"],r["mode"],.005,SHIFT,JAC,"boundary_violation_pct"]["p_holm"] for r in shifted]
    text.append(rf"""4. **OOD 方差平移达到实测步风险目标。** $\sigma_v=0.005$ 时，1A 的边界越界率由 5.56% / 5.41% 降为 0.54% / 0.47%，同时角度 RMSE 增加 0.00360 / 0.00558 rad。Franka 的 8 组边界越界率均低于 5%，范围 {limits(shift_rates,'.2f')}%，相对未平移 JacBlock 的全程 RMSE 最大增加 {max_rmse_increase:.3f} mm，其中 {sum(p<.05 for p in shift_p)}/8 组达到 Holm 校正显著性。八组边界差异的未校正双侧 $p$ 均小于 0.008。1A 的 Shift 回合越界率为 53% / 46%，输入成本由 105.01 / 109.06 降至 80.68 / 83.63。Franka 墙法向的一步预测误差 RMS 从模型标准差的 2.48–2.58 倍降到 0.99–1.03 倍，和测试扰动方差变化吻合。""")
    latency_rows = {r["mode"]:r for r in result["latency"] if r["variant"]==JAC}
    bi, lifted = (latency_rows[mode] for mode in MODES)
    speed = 100*(1-lifted["assembly_mean"]/bi["assembly_mean"])
    text.append(f"""5. **实时性通过，双模式速度优势以实测总耗时为准。** control-lifted 的组装均值 {lifted['assembly_mean']:.3f} ms，bilinear 为 {bi['assembly_mean']:.3f} ms。预计算使组装时间减少 {speed:.1f}%。总耗时为 {lifted['total_mean']:.3f} / {bi['total_mean']:.3f} ms，P95 为 {lifted['total_p95']:.3f} / {bi['total_p95']:.3f} ms，control-lifted 的 300 次测量有 {lifted['below_5ms_pct']:.1f}% 小于 5 ms。组装收益主要被较高的门控/Jacobian 开销抵消，总耗时只少 {bi['total_mean']-lifted['total_mean']:.3f} ms。""")
    text.append(f"""**异常与风险口径。** 共有 {verified['qp_solves']:,} 次求解返回 Solved，AlmostSolved {verified['qp_almost_solves']:,} 次，求解失败 {verified['qp_failures']:,} 次。最高组均值松弛激活率为 {verified['max_group_slack_pct']:.2f}%，全实验最大松弛为 {verified['max_slack']:.6g}。PyBullet 发出既有 URDF 惯性参数缺失提示。5% 是在名义高斯模型和松弛为零时每拍单墙的概率设定。回合越界、任意墙越界、模型偏差和松弛激活须使用相应的实测统计。 [逐回合 CSV](tables/episodes.csv) · [求解与配对校验](verification.json) · [代表轨迹归档](trajectory_samples.tar)""")
    text.append(r"""### CLI 复现

在远程 RDKRC2 根目录执行，`src` 指向随报告保存的源码在仓库内的对应目录。

```bash
set -e
src=experiments/cc_kmpc
export PYTHONPATH=experiments:experiments/cautious_lqt:experiments/rep_verification:experiments/rep_verification_detl2:experiments/closed_loop_detl2:experiments/closed_loop_manifold:$src
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONUNBUFFERED=1 MPLBACKEND=Agg
py=/home/xyrrrrrrrr/.conda/envs/DL/bin/python
prior=results/closed_loop_detl2_h5_20261203
gate=results/diag_manifold_dare_20261203
heads=results/rep_verification_detl2_20261203
out=results/cc_kmpc_h5_20261203
mkdir -p "$out/source"
cp -r "$src/"*.py "$src/tests" "$out/source/"
"$py" - <<'PY' > "$out/solvers.log"
from importlib.metadata import PackageNotFoundError, version
for package in ("osqp", "daqp", "clarabel", "proxsuite", "quadprog", "qpsolvers"):
    try:
        print(package, version(package))
    except PackageNotFoundError:
        print(package, "absent")
PY
"$py" -m pytest -q -s "$src/tests/test_cc_kmpc.py" > "$out/pytest_timing_revision.log" 2>&1
"$py" "$src/run_cc_kmpc.py" --prior "$prior" --gate "$gate" --heads "$heads" --output "$out" --workers 20 > "$out/run.log" 2>&1
"$py" "$src/summarize_cc.py" --output "$out" > "$out/summarize.log" 2>&1
"$py" "$src/plot_cc.py" --output "$out" > "$out/plot.log" 2>&1
tar -C "$out" -cf "$out/trajectory_samples.tar" -T <(cd "$out" && find shards -maxdepth 1 -name '*.npz' | sort)
(cd "$out" && sha256sum trajectory_samples.tar > trajectory_samples.sha256)
"$py" "$src/gen_report.py" --output "$out"
```

[仿真脚本](source/run_cc_kmpc.py) · [单元测试](source/tests/test_cc_kmpc.py) · [汇总脚本](source/summarize_cc.py) · [绘图脚本](source/plot_cc.py)""")
    (root/"REPORT.md").write_text("\n\n".join(text)+"\n",encoding="utf-8")


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",required=True,type=Path)
    render(parser.parse_args().output)
