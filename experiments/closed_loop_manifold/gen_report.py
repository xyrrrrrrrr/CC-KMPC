"""Assemble the Chinese benchmark report from the verified summary."""

import argparse
import json
from pathlib import Path


def table(headers, rows, align=None):
    count = len(headers)
    align = align or ["---"] * count
    assert all(len(row) == count for row in rows)
    return "\n".join(
        "| " + " | ".join(map(str, row)) + " |"
        for row in (headers, align, *rows)
    )


def pm(row, field, fmt=".5g"):
    return f"{row[field+'_mean']:{fmt}} ± {row[field+'_std']:{fmt}}"


def pair(row, left, right, fmt=".4g"):
    return f"{row[left]:{fmt}} / {row[right]:{fmt}}"


def delta(row):
    return f"{row['mean']:+.4g} ± {row['std']:.4g}"


def counts(row):
    return f"{row['win']}/{row['tie']}/{row['loss']}"


def make_report(output):
    results = json.loads((output/"summary.json").read_text())
    verified = json.loads((output/"verification.json").read_text())
    timing = json.loads((output/"execution.json").read_text())
    out = []
    out.append(r"""# `Det-L2 + JacBlock-Diag` 流形终端谨慎 LQT 正式闭环验证报告（$H=5$）

**No-Go。** 本轮未获得可归因于谨慎 Riccati 项的实际闭环收益。Franka 的名义 LQT 已取得相对于 Phys-LQR 的跟踪改善，谨慎项带来的附加动作很小。""")
    out.append(r"""## 0. 实验配置确认

- 直接读取 Step 0 的四组 $P_{x,\infty},K_{x,\infty}$，终端取 $C^\top P_{x,\infty}C$。检查点种子依次为倒立摆 bilinear 53、control-lifted 53、Franka bilinear 53、control-lifted 2。八个权重文件的 SHA-256 与 Step 0 一致。 [完整配置与权重哈希](config.json)
- 倒立摆的 $Q_{\rm phys}=\operatorname{diag}(5,0.01)$、$R_{\rm phys}=0.1$，归一化为 $Q_n=\operatorname{diag}(5\pi^2,0.64)$、$R_n=6.4$。Franka 的 $Q_{\rm phys}=\operatorname{diag}([10]^{10},[0]^4)$、$R_{\rm phys}=0.1I_7$，归一化为 $Q_n=\operatorname{diag}(3.6,4.9,4.9,8.1,1.6,4.9,1.6,10,10,10,0,0,0,0)$、$R_n=0.009I_7$。
- 统一 $H=5$、$u_{\rm warm}=0$、$K_{\rm warm}=K_{x,\infty}C$、`kappa_safe=0`，轨迹直接送入控制器。Phys-LQR 用当拍参考。总成本为 200 或 3000 拍物理状态跟踪成本与实际输入成本之和。Franka 的末端指标以转移后位置与对应拍目标计算。
- 倒立摆种子为 10001–10100，Franka 为 26112621–26112625。每个配对组共享初值及归一化高斯扰动。Franka 纳入可选 0.003 档。Shift 依协议在倒立摆 0.003、0.005 及 Franka 0.005 运行。在 0.002 时 shift 等于零，内部信号直接采用 Full 的数值。""")
    out.append(
        f"- 完成 **{verified['episodes']:,} 回合、{verified['steps']:,} 步**。"
        f"倒立摆 {verified['pendulum_episodes']:,} 回合，Franka {verified['franka_episodes']} 回合。"
        f"20 个进程的闭环耗时 **{timing['simulation_s']:.2f} s**，"
        f"串行微基准 {timing['microbenchmark_s']:.2f} s。"
        f"纳入核对的 {verified['zero_noise_parity']['episodes_checked']} 个零噪声回合与 Step 0 状态和动作逐点一致。"
        " [执行日志](run.log) · [结果校验](verification.json)"
    )

    out.append(r"""## 1. 不稳定倒立摆闭环结果（100 paired seeds × 200 steps）

### 1.1 主对照表（$\sigma_v \in \{0,0.002,0.003,0.005\}$）

表中 $m_{\mathrm{tail}}$ 为回合均值 ± 样本标准差，其余连续指标为回合均值。""")
    out.append(table(
        ("模式", r"$\sigma_v$", "变体", "MS-Success (%)", r"$\hat m_{\mathrm{tail}}$",
         "角度 RMSE (rad)", "输入成本", "总成本"),
        [(r["mode"], f"{r['sigma']:g}", r["variant"], f"{r['success_pct']:.0f}", pm(r,"tail"),
          f"{r['angle_rmse_mean']:.6f}", f"{r['input_cost_mean']:.6f}", f"{r['total_cost_mean']:.6f}")
         for r in results["pendulum"]],
        ["---","---:","---",*["---:"]*5]
    ))
    out.append("[主对照 CSV](tables/pendulum.csv) · [角度轨迹图](plots/pendulum_angle_trajectories.pdf)")
    selected = [r for r in results["paired"] if r["variant"] == "Cautious-Full" and r["baseline"] == "Nominal-LQT"
                and r["sigma"] in (.002,.005)]
    pendulum = [r for r in selected if r["task"] == "pendulum" and r["metric"] in ("tail","total_cost")]
    out.append(r"""**Full − Nominal 配对差值。** 负数表示误差或成本下降。胜/平/负按对应回合计算。""")
    out.append(table(
        ("模式", r"$\sigma_v$", "指标", "均值 ± 标准差", "胜/平/负", "Holm 校正 p"),
        [(r["mode"],f"{r['sigma']:g}",r["metric"],delta(r),counts(r),f"{r['p_holm']:.4g}") for r in pendulum]
    ))
    out.append(r"""四组配对的成功标签均为 0/100/0。连续指标对配对均值差做双侧符号翻转检验，倒立摆用 65,536 次蒙特卡洛翻转，Franka 枚举 32 种符号分配。成功率用精确 McNemar。倒立摆 114 项、Franka 136 项分别做 Holm 校正。配对 CSV 提供未校正 $p$、校正 $p$、配对 bootstrap 95% 区间及胜/平/负。连续指标的平局用 `rtol=1e-10`、`atol=1e-12`。 [全部配对检验](tables/paired.csv)""")

    out.append(r"### 1.2 Open-Loop vs. Closed-Loop Jacobian Rollout 对照（$\sigma_v=0.005$, `Cautious-Full`）")
    out.append(table(
        ("模式", "Rollout", r"Mean/Max $\operatorname{Tr}(\bar\Sigma_H)$",
         r"Mean/Max $\operatorname{Tr}(\Lambda_0)$", r"Median/Max $\rho_R$", "MS-Success (%)", "总成本"),
        [(r["mode"],r["rollout"],pair(r,"cov_trace_mean","cov_trace_max"),pair(r,"adj_trace_mean","adj_trace_max",".6g"),
          pair(r,"rho_R_median","rho_R_max"),f"{r['success_pct']:.0f}",f"{r['total_cost_mean']:.7f}")
         for r in results["pendulum_rollout"]]
    ))
    out.append("闭环 Jacobian 将两种模式的终端协方差迹均值分别降低约 27.6% 和 17.4%，伴随矩阵迹均值分别降低 69.9% 和 70.3%。两种模式的成功率保持原值。 [A/B 对照 CSV](tables/pendulum_rollout.csv)")

    out.append(r"""## 2. Franka 轨迹跟踪闭环结果（Eight & Star，5 paired seeds × 3000 steps）

末端 RMSE 为回合均值 ± 样本标准差。最大误差栏为每回合峰值的均值 / 五回合全局峰值。`ms/步` 是并行仿真时记录的控制调用均值，Phys-LQR 计时为静态反馈。""")
    out.append(table(
        ("任务","模式",r"$\sigma_v$","变体","末端 RMSE (m)","最大误差 (m)","输入成本","总成本","ms/步"),
        [(r["task"].title(),r["mode"],f"{r['sigma']:g}",r["variant"],pm(r,"rmse_m",".7g"),
          pair(r,"max_error_m_mean","max_error_m_max",".6f"),f"{r['input_cost_mean']:.6f}",
          f"{r['total_cost_mean']:.6f}",f"{r['total_ms_mean']:.3f}") for r in results["franka"]]
    ))
    out.append("[主对照 CSV](tables/franka.csv) · [跟踪误差曲线](plots/franka_tracking_error.pdf) · [末端路径图](plots/franka_cartesian_paths.pdf)")
    out.append("**Full − Nominal 配对差值。** 每组 5 个配对。")
    out.append(table(
        ("任务","模式",r"$\sigma_v$",r"$\Delta$ RMSE (m) 均值 ± 标准差",r"$\Delta$ 总成本均值 ± 标准差"),
        [(r["task"].title(),r["mode"],f"{r['sigma']:g}",delta(r),
          delta(next(z for z in selected if (z["task"],z["mode"],z["sigma"],z["metric"])
                     ==(r["task"],r["mode"],r["sigma"],"total_cost"))))
         for r in selected if r["task"] != "pendulum" and r["metric"] == "rmse_m"]
    ))

    out.append(r"""## 3. 谨慎控制内部信号量级与耗时分解

### 3.1 内部信号量级

$\rho_R,\rho_q$ 使用全部闭环步以及 $i=1,\ldots,4$。动作在 Full 或 Full+Shift 的同一轨迹状态、同一热启动下对照，取经输入恢复及限幅后的物理命令。倒立摆输入与 Franka 关节速度分别采用对应的物理单位。相对动作变化列为 Mean / P95。""")

    def signal_triplet(r, name):
        return " / ".join(f"{r[name+'_'+stat]:.4g}" for stat in ("median","p95","max"))

    signals = results["signals"]
    out.append(table(
        ("系统/任务","模式",r"$\sigma_v$ & Shift",
         r"$\rho_R$ (Med / P95 / Max)",r"$\rho_q$ (Med / P95 / Max)",
         r"$\|\Delta u\|_2$ (Mean / P95)","相对动作改变量 (%)",
         r"$\operatorname{Tr}(\bar\Sigma_H)$ Mean/Max",r"$\operatorname{Tr}(\Lambda_0)$ Mean/Max"),
        [("倒立摆" if r["task"] == "pendulum" else r["task"].title(),r["mode"],
          f"{r['sigma']:g} · " + ("+Shift" if r["variant"].endswith("+Shift") else "Full"),
          signal_triplet(r,"rho_R"),signal_triplet(r,"rho_q"),pair(r,"delta_u_mean","delta_u_p95"),
          pair(r,"relative_delta_u_pct_mean","relative_delta_u_pct_p95"),
          pair(r,"cov_trace_mean","cov_trace_max"),pair(r,"adj_trace_mean","adj_trace_max",".6g")) for r in signals]
    ))
    out.append("0.002 档的 Full 数值也对应同一物理块的零平移。表外噪声档和其余变体的协方差与伴随矩阵统计见逐组诊断。 [信号 CSV](tables/signals.csv) · [全组诊断 CSV](tables/diagnostics_all.csv)")

    out.append(r"### 3.2 Franka 串行 CPU 微基准（$H=5$, ms）")
    out.append("每组单线程 20 次预热、300 次测量。在 Eight 的固定状态和参考输入上重放。表中为均值，额外给出总时延 P95。")
    out.append(table(
        ("模式","变体","Rollout + Jacobians","LQT 反向递推","总耗时","总耗时 P95"),
        [(r["mode"],r["variant"],*[f"{r[k]:.4f}" for k in
                          ("rollout_jac_ms_mean","backward_ms_mean","total_ms_mean","total_ms_p95")])
                          for r in results["latency"]]
    ))
    out.append("总耗时包含反向递推后的输入恢复、限幅及新热启动计划更新。 [微基准 CSV](tables/latency.csv) · [300 次原始计时](microbenchmark.json)")

    out.append(r"""## 4. 控制器创新性 Go/No-Go 裁决

1. **倒立摆。** 各噪声档开启谨慎项后的成功标签和 Nominal-LQT 逐种子一致。相对于 Phys-LQR，两种谨慎变体在 8 个模式–噪声组合的尾误差均显著增大。`Cautious-R` 在 8 组相对于 Nominal-LQT 的总成本降低通过 Holm 校正，最大绝对下降仅 $3.14\times10^{-6}$，相对下降不到 $2.8\times10^{-6}\%$。`Cautious-Full` 的 bilinear 在 4 档均显著抬高尾误差及总成本。0.005 时成功率为 28% / 25%，Phys-LQR 为 34% / 26%。
2. **Franka。** 16 个任务–模式–噪声组合中，Nominal-LQT 相对 Phys-LQR 的 RMSE 下降 1.41–2.03 mm，总成本下降 5.62%–8.76%，输入成本变化为 −0.36% 至 +0.25%。相对 Nominal-LQT，`Cautious-R` / `Cautious-Full` 的平均 RMSE 差均小于 $2.75\times10^{-8}$ m 的绝对值，最大平均总成本差约 $7.34\times10^{-4}$。5 个配对的双侧精确检验最小可达 $p=0.0625$，Franka 的两组基线比较均无 5% 水平显著结果。
3. **动作与 OOD 平移。** 表中 $\rho_R$ 的全组最大值为 $4.45\times10^{-5}$，物理动作范数变化的最大组均值为 $3.92\times10^{-5}$。在 0.005 时，Shift 将 Franka 的平均协方差迹提高约 6.3 倍，最大平均 RMSE 变化仍低于 $2.68\times10^{-8}$ m。倒立摆 Shift 在 bilinear 小幅抬高尾误差和总成本，control-lifted 的尾误差下降 $5.10\times10^{-9}$，两种模式的成功标签均逐回合一致。上述结果支持当前配置的 No-Go。
4. **异常记录。** 4,140 回合均完成，状态越界为 0。1,577 个回合至少有一维输入触发限幅，单回合最高饱和元素占比为 13%。含噪倒立摆的成功率随噪声上升而下降。倒立摆零参考时，末级的 $s_H=-\widetilde P_fz^{\mathrm{des}}_H=0$，因此 $\rho_q$ 分母取 $10^{-8}$，最大比值约 $1.42\times10^4$，当拍 $\|q_{\rm cov}\|_2$ 约 $1.42\times10^{-4}$。倒立摆 bilinear 的 Shift 有一次名义物理命令仅 $2.08\times10^{-6}$，动作差 $4.02\times10^{-5}$ 使相对改变量达到 1,933%。串行微基准中 Full 的平均延迟比 Nominal 增加 0.256 ms / 0.057 ms。PyBullet 日志记录已有 URDF 惯性缺失提示。 [原始逐步轨迹、动作与内部信号](rollout_shards.tar) · [逐回合 CSV](tables/episodes.csv)

### CLI 复现

在有 Step 0 参考与四组权重的 RDKRC2 根目录运行。

```bash
export PYTHONPATH=experiments:experiments/cautious_lqt:experiments/rep_verification:experiments/rep_verification_detl2:experiments/closed_loop_detl2
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONUNBUFFERED=1 MPLBACKEND=Agg
py=/home/xyrrrrrrrr/.conda/envs/DL/bin/python
src=experiments/closed_loop_manifold
prior=results/closed_loop_detl2_h5_20261203
gate=results/diag_manifold_dare_20261203
out=results/closed_loop_manifold_h5_20261203
mkdir -p "$out"
"$py" "$src/run_benchmark.py" --design "$gate/local_physics.json" --prior "$prior" --output "$out" --workers 20 --franka-sigma003 > "$out/run.log" 2>&1
"$py" "$src/summarize.py" --output "$out" --gate "$gate" --prior "$prior" > "$out/summarize.log" 2>&1
"$py" "$src/plot_trajectories.py" --output "$out" --prior "$prior" > "$out/plot.log" 2>&1
"$py" "$src/gen_report.py" --output "$out"
tar -C "$out" -cf "$out/rollout_shards.tar" shards
```

[仿真脚本](source/run_benchmark.py) · [统计脚本](source/summarize.py) · [绘图脚本](source/plot_trajectories.py) · [报告脚本](source/gen_report.py)""")
    (output/"REPORT.md").write_text("\n\n".join(out)+"\n",encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    make_report(parser.parse_args().output)
