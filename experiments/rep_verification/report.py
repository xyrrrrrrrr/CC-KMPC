"""Validate experiment completeness and export a Chinese report plus numeric CSV tables."""

import argparse
import csv
import json
from itertools import product
from pathlib import Path

import numpy as np

from data import HORIZON, NOISES, SIZES, SPLIT_SEEDS, SYSTEMS, archive
from metrics import summary
from moment_audit import HORIZONS, MOMENT_HEADS
from stage1 import ABLATION, MODES, SEEDS, model_path
from stage2 import EFFICIENCY, FRACTIONS, HEADS, head_path

CASES = tuple(product(SYSTEMS, MODES))
REP = ("mse_1", "mse_5", "mse_10", "mse_15", "recon_mse", "sigma", "jac", "nar",
       "effrank", "observable_variance", "spectral", "op_norm")
REP_LABELS = ("1 步 MSE", "5 步 MSE", "10 步 MSE", "15 步 MSE", "重构 MSE", "σφ",
              "平均 Jacobian Frobenius 范数", "NAR", "有效秩", "编码总方差", "ρ(A)", "算子潜块范数")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def label(system):
    return "倒立摆" if system == "pendulum" else "Franka"


def num(x):
    return f"{x:.6g}"


def metric(x):
    if x is None:
        return "—"
    return num(x["mean"]) + " ± " + num(x["std"])


def stat(values):
    typed = [v for v in values if v is not None]
    return summary(typed) if typed else None


def meanstat(value):
    return value["mean"]


def write_csv(folder, name, rows):
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with (folder / f"{name}.csv").open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def numeric_aggregates(rows, key_columns, measures):
    exported = []
    for row in rows:
        flat = {key: row[key] for key in key_columns}
        for key in measures:
            cell = row[key]
            flat[f"{key}_mean"] = meanstat(cell) if cell else None
            flat[f"{key}_std"] = cell["std"] if cell else None
        exported.append(flat)
    return exported


def table(columns, rows):
    yield "| " + " | ".join(columns) + " |"
    yield "| " + " | ".join("---" for _ in columns) + " |"
    for row in rows:
        assert len(row) == len(columns), (len(row), len(columns))
        yield "| " + " | ".join(num(v) if isinstance(v, (float, np.floating)) else str(v) for v in row) + " |"
    yield ""


def collect(root):
    selections, rep, b, cause, moments, ood, latency = {}, [], [], {}, [], [], []
    for system, mode in CASES:
        name = f"{system}/{mode}"
        selections[name] = read(model_path(root, system, mode, "A", "selection.json"))
        for variant, seed in product(ABLATION, SEEDS):
            result = read(model_path(root, system, mode, "A", f"{variant}_{seed}") / "test.json")
            for sigma in NOISES:
                rep.append(dict(system=system, mode=mode, variant=variant, seed=seed,
                                noise=sigma, **result["tests"][str(sigma)]))
        for seed, fraction in product(SEEDS, FRACTIONS):
            for head in HEADS if fraction == 1. else EFFICIENCY:
                result = read(head_path(root, system, mode, head, seed, fraction) / "metrics.json")
                assert result["transitions"] == int(SIZES[system][0]*fraction)*HORIZON
                b.append(dict(system=system, mode=mode, **result))
        prefix = root / "evaluation" / f"{system}_{mode}"
        result = read(prefix.with_suffix(".moments.json"))
        c = result["causal"]
        assert (c["anchors"], c["repeats"]) == (500, 200)
        assert len(result["nominal"]) == 24 and len(result["ood"]) == 16
        assert all((row["anchors"], row["repeats"]) == (200, 500) for row in result["nominal"])
        cause[name] = dict(seed=result["seed"], **c)
        for row_list, target in ((result["nominal"], moments), (result["ood"], ood)):
            target.extend(dict(system=system, mode=mode, seed=result["seed"], **row) for row in row_list)
        packet = read(prefix.with_suffix(".latency.json"))
        assert packet["seed"] == result["seed"]
        assert len(packet["rows"]) == 6 and all(r["n_runs"] == 300 for r in packet["rows"])
        latency.extend(dict(system=system, mode=mode, seed=result["seed"], **r) for r in packet["rows"])
    assert len(rep) == 300 and len(b) == 144 and len(moments) == 96 and len(ood) == 64
    return selections, rep, b, cause, moments, ood, latency


def aggregate(rep, covariance):
    a_groups = []
    for (system, mode), variant, sigma in product(CASES, ABLATION, NOISES):
        rows = [r for r in rep if (r["system"], r["mode"], r["variant"], r["noise"]) ==
                (system, mode, variant, sigma)]
        assert len(rows) == len(SEEDS)
        a_groups.append(dict(system=system, mode=mode, variant=variant, noise=sigma,
                             **{key: stat([r.get(key) for r in rows]) for key in REP}))
    b_groups = []
    for (system, mode), fraction in product(CASES, FRACTIONS):
        for variant in HEADS if fraction == 1. else EFFICIENCY:
            rows = [r for r in covariance if (r["system"], r["mode"], r["variant"], r["fraction"]) ==
                    (system, mode, variant, fraction)]
            assert len(rows) == len(SEEDS)
            b_groups.append(dict(
                system=system, mode=mode, variant=variant, fraction=fraction,
                parameters=rows[0]["parameters"],
                train_nll=stat([r["train"]["nll"] for r in rows]),
                val_nll=stat([r["val"]["nll"] for r in rows]), gap=stat([r["gap"] for r in rows]),
                phys_nll=stat([r["val"]["phys_nll"] for r in rows]),
                nmse_phys=stat([r["val"]["nmse_phys"] for r in rows]),
                nmse_full=stat([r["val"]["nmse_full"] for r in rows]),
                mse_1=stat([r["mse"]["mse_1"] for r in rows]),
                mse_10=stat([r["mse"]["mse_10"] for r in rows]),
                seconds=stat([r["seconds"] for r in rows])))
    return a_groups, b_groups


def exp_a(selections, rep):
    yield "## 1. 实验组 A：Stage I 抗噪机理与内部消融\n"
    yield "### 1.1 二维帕累托扫描摘要（1 seed）\n"
    yield ("在验证集上比较 1、10、15 步 MSE、NAR 和有效秩的倒数。先取帕累托前沿，"
           "再选相对各项网格最优值的最大对数偏差最小的点。Det-L2 的系数按同一验证集的 10 步 MSE 单独选定。\n")
    grid = []
    selected = []
    for name, s in selections.items():
        system, mode = name.split("/")
        selected.append((label(system), mode, s["damping"], s["kl"], s["l2"], len(s["frontier"])))
        for j, row in enumerate(s["sweep"]):
            v = row["val"]
            grid.append((label(system), mode, row["damping"], row["kl"],
                         "选定" if j == s["row"] else "前沿" if j in s["frontier"] else "",
                         *(v[key] for key in ("mse_1", "mse_10", "mse_15", "jac", "nar", "effrank", "sigma"))))
    yield from table(("系统", "模式", "λdamp*", "λKL*", "λL2*", "帕累托点数"), selected)
    yield from table(("系统", "模式", "λdamp", "λKL", "选择", "1 步 MSE", "10 步 MSE", "15 步 MSE",
                      "平均 Jacobian 范数", "NAR", "有效秩", "σφ"), grid)
    yield "### 1.2 五变体主消融（3 seeds，mean ± std）\n"
    yield "无重构目标的变体以 — 标记重构 MSE。确定性变体的后验标准差以同样方式标记。\n"
    for sigma in (0., .002):
        yield f"#### σv = {sigma:g}\n"
        yield from table(("系统", "模式", "变体", *REP_LABELS),
                         [(label(r["system"]), r["mode"], r["variant"], *(metric(r[k]) for k in REP))
                          for r in rep if r["noise"] == sigma])


def exp_b(b):
    yield "## 2. 实验组 B：Stage II 协方差头架构、两阶段解耦与样本效率\n"
    yield "### 2.1 六变体主对比（100% 数据，3 seeds）\n"
    yield ("NLL 包含高斯常数项，每个样本按整向量计算。参数量是协方差头参数。"
           "Const-Cov 计对称矩阵的独立元素。Joint-E2E 额外训练的 Stage I 参数数量见种子明细。"
           "Joint-E2E 从头优化 Stage I 损失与完整 NLL 之和，提升坐标随训练而改变。\n")
    yield from table(("系统", "模式", "变体", "协方差参数", "Train NLL", "Val NLL", "Gap", "Phys Val NLL",
                      "NMSE phys", "NMSE full", "验证 1 步 MSE", "验证 10 步 MSE"),
                    [(label(r["system"]), r["mode"], r["variant"], r["parameters"],
                      *(metric(r[k]) for k in ("train_nll", "val_nll", "gap", "phys_nll", "nmse_phys", "nmse_full", "mse_1", "mse_10")))
                     for r in b if r["fraction"] == 1.])
    yield "### 2.2 样本效率曲线（10% / 30% / 100%）\n"
    yield ("每个种子的子集按轨迹配对，10% 包含于 30% 中。样本效率比较控制了 batch、epoch 上限、"
           "验证集和选优规则，每个 epoch 的更新次数随训练集大小变化。\n")
    yield from table(("系统", "模式", "数据 %", "变体", "Val NLL", "Overfit Gap", "NMSE full"),
                    [(label(r["system"]), r["mode"], int(100*r["fraction"]), r["variant"],
                      *(metric(r[k]) for k in ("val_nll", "gap", "nmse_full")))
                     for r in b if r["variant"] in EFFICIENCY])


def percent(x):
    return f"{100*x:.4f}%"


def pair(x):
    return f"{num(x[0])} / {num(x[1])}"


def exp_c(cause):
    yield "## 3. 实验组 C：“上帝视角”物理因果假设验真（MC N=500 × M=200）\n"
    yield ("从标称测试轨迹处在观测盒中的转移均匀抽取 500 对状态和动作。每对状态和动作先执行固定的真实转移，"
           "再叠加 200 份独立过程噪声。MC 去相关指标使用减去每个锚点经验均值的纯噪声样本。"
           "下表纯噪声占比使用每对迹占比的均值，括号内另列汇总迹比。\n")
    def noise(x):
        return percent(x["pair_mean"]) + " (" + percent(x["pooled"]) + ")"
    yield from table(("系统", "模式", "Stage I 种子", "一阶传播 CosSim / RelFro", "验证原始 Mean / Max",
                      "验证去一阶 Mean / Max", "MC 原始 Mean / Max", "MC 去一阶 Mean / Max",
                      "物理纯噪声占比", "提升纯噪声占比"),
                    [(label(name.split("/")[0]), name.split("/")[1], r["seed"],
                      pair([r["alignment_cos"], r["alignment_rel_fro"]]), pair(r["raw_corr_val"]),
                      pair(r["residual_corr_val"]), pair(r["raw_corr_noise"]), pair(r["residual_corr_noise"]),
                      noise(r["noise_share_phys"]), noise(r["noise_share_full"]))
                     for name, r in cause.items()])
    yield from table(("系统", "模式", "协方差头", "预测一阶方差占比", "RelFro 对纯噪声", "RelFro 对总二阶矩"),
                    [(label(name.split("/")[0]), name.split("/")[1], head,
                      percent(scores["first_order_share"]), scores["rel_fro_noise"], scores["rel_fro_total"])
                     for name, r in cause.items() for head, scores in r["heads"].items()])


def exp_d(moments):
    yield "## 4. 实验组 D：多步矩传播保真度（H=15，MC N=200 × M=500）\n"
    yield ("不同协方差头共享同一个 Stage I 检查点、初始状态和开环动作。"
           "矩传播采用固定输入的解析状态 Jacobian，每一步先传播上一状态的协方差，再加入当前转移协方差。\n")
    for system, mode in CASES:
        yield f"### {label(system)} · {mode}\n"
        rows = [r for r in moments if (r["system"], r["mode"]) == (system, mode)]
        yield from table(("步数", "协方差头", "物理 NLL", "NMSE", "椭球覆盖 68/90/95%", "边际覆盖 68/90/95%",
                          "W₂", "logdet/n", "预测迹", "MC 迹", "迹倍率"),
                        [(r["horizon"], r["head"], r["nll"], r["nmse"],
                          " / ".join(percent(r[f"ell_{p}"]) for p in (68, 90, 95)),
                          " / ".join(percent(r[f"marg_{p}"]) for p in (68, 90, 95)),
                          r["w2"], r["logdet_per_dim"], r["trace"], r["mc_trace"], r["trace"]/r["mc_trace"])
                         for r in sorted(rows, key=lambda r: (r["horizon"], r["head"]))])


def exp_e(rep, moments, ood, latency):
    yield "## 5. 实验组 E：跨噪声压力测试与双模式计算剖析\n"
    yield "### 5.1 OOD 噪声测试\n"
    checks = {(r["system"], r["mode"], r["variant"], r["noise"]): metric(r["mse_10"]) for r in rep}
    yield from table(("系统", "模式", "变体", "σ=0", "σ=.001", "σ=.002", "σ=.003", "σ=.005"),
                    [(label(system), mode, v, *(checks[(system, mode, v, s)] for s in NOISES))
                     for (system, mode), v in product(CASES, ABLATION) if v != "NoRecon-Damped"])
    yield ("JacBlock-Diag 的协方差平移只在 σ ≥ .002 使用，σ=.002 的平移量为零。"
           "标称条件复用 D 组的每锚点 500 次采样。其他噪声水平使用相同 200 个锚点和每锚点 200 次采样。\n")
    for system, mode in CASES:
        yield f"#### {label(system)} · {mode}\n"
        rows = [r for r in ood if (r["system"], r["mode"]) == (system, mode)]
        yield from table(("σv", "步数", "物理块平移", "NLL", "NMSE", "90% 椭球覆盖", "W₂"),
                        [(r["sigma"], r["horizon"], "有" if r["shifted"] else "无", r["nll"], r["nmse"],
                          percent(r["ell_90"]), r["w2"])
                         for r in sorted(rows, key=lambda r: (r["sigma"], r["horizon"], r["shifted"]))])
    yield "### 5.2 双模式精度与耗时分解（H=5 / 8 / 15）\n"
    yield ("耗时使用 JacBlock-Diag，每次输入一条序列。每个设置预热 20 次，实测 300 次。"
           "GPU 各段计时由 CUDA 同步隔开。参数量同时列出已分配总量和部署前向实际使用量。\n")
    w2 = {(r["system"], r["mode"], r["horizon"]): r["w2"]
          for r in moments if r["head"] == "JacBlock-Diag"}
    yield from table(("系统", "模式", "H", "设备", "总参数 / 部署参数", "10 步 MSE", "W₂(5)", "W₂(10)",
                      "编码与均值 ms", "解析 Jacobian ms", "协方差头与传播 ms", "总时间 ms"),
                    [(label(r["system"]), r["mode"], r["horizon"], r["device"],
                      f"{r['params_total']} / {r['params_deployed']}",
                      checks[(r["system"], r["mode"], "Damped-VAE", .002)], w2[(r["system"], r["mode"], 5)],
                      w2[(r["system"], r["mode"], 10)],
                      *(metric(r[k]) for k in ("rollout", "jacobians", "cov_prop", "total"))) for r in latency])


def setup(root, stage_a, stage_b, header):
    yield "# 概率表征独立验证与诊断报告\n"
    yield "## 0. 实验配置与数据规模\n"
    yield ("- 倒立摆使用 Δt=0.02 s 的半隐式 Euler。先按 θ̈=15 sin θ + 3u 更新角速度，"
           "再用新速度更新角度。归一化尺度为 (π, 8)，输入限幅和尺度均为 8。"
           "轨迹初值均匀分布在角度 ±3 rad 和速度 ±2 rad/s。\n"
           "- Franka Panda 使用仓库 URDF、PyBullet 关节目标速度伺服和重力 (0, 0, −9.81)。"
           "每个 0.02 s 控制步含 10 个子步，关节速度命令限幅及尺度均为 0.3 rad/s。"
           "状态由七个关节角及七个关节速度组成，中心取仓库复位姿态及零速度。"
           "关节角归一化尺度为 (0.60, 0.70, 0.70, 0.90, 0.40, 0.70, 0.40)，速度尺度为 1。"
           "初始状态在复位中心附近按位置 ±0.35 rad 和速度 ±0.15 rad/s 均匀抽取。"
           "每条轨迹或 MC 分支恢复同一空白仿真器快照后设置关节状态。"
           "联合 I/O 的 12 步对照与原仿真接口最大偏差为 3.33e−16。\n"
           "- 每条轨迹含 16 个状态和 15 个转移，输入预先采样。过程噪声在每步转移后注入归一化状态。"
           "训练和验证使用 σv=.002。不同噪声测试条件共享初值、动作与标准正态随机数。"
           "全部 MSE、NLL、校准、相关与矩传播指标均在归一化坐标中计算。"
           "多步 MSE 从各条轨迹的第一个状态出发，潜坐标自由递推。\n"
           "- 扫描和 L2 调优使用训练种子 2，主对比使用 2、17、53。"
           f"数据种子按训练、验证、测试分别为 {tuple(SPLIT_SEEDS.values())}。"
           "C、D、E 的矩传播比较在每个系统和模式内按验证 10 步 MSE 选定共用的 Stage I 种子。\n"
           "- 两张 RTX 4090，PyTorch 2.5.0+cu124，训练使用 float32 和 Adam，初始学习率 0.001，"
           "batch 8192。学习率在验证损失停滞时减半，验证早停耐心值 10 个 epoch。"
           "Stage I 以各变体训练目标在验证集上的值选检查点。Stage II 冻结模型以验证 NLL 选优，"
           "Joint-E2E 以验证联合目标选优。\n")
    yield from table(("系统", "训练轨迹 / 转移", "验证轨迹 / 转移", "每个噪声条件测试轨迹 / 转移", "数据生成累计秒数"),
                    [(label(system), *(f"{n:,} / {n*HORIZON:,}" for n in SIZES[system]),
                      sum(read(root/"data"/f"{system}_dataset_times.json").values())) for system in SYSTEMS])
    yield from table(("阶段", "配置与种子数", "最多 epoch", "实跑 epoch 范围", "到上限", "GPU 拟合耗时累计（秒）"),
                    [(name, len(rows), cap, f"{min(r['epochs'] for r in rows)}–{max(r['epochs'] for r in rows)}",
                      sum(r["epochs"] == cap for r in rows), sum(r["seconds"] for r in rows))
                     for name, rows, cap in (("Stage I", stage_a, 64), ("Stage II 迭代拟合", stage_b, 40))])
    yield ("Stage I 的累计耗时按实际拟合次数计算，主消融复用的两类网格权重只计一次。"
           "Stage II 耗时含各对象的训练与回算验证分数。两个统计均为逐任务时间之和。"
           "12 个 Const-Cov 在训练残差上直接估计。逐配置、逐 epoch 用时见归档。\n")
    yield ("新增 rep_verification 下的 data.py、metrics.py、stage1.py、stage2.py、moment_audit.py、"
           "report.py 和 tests/test_rep_metrics.py。cautious_lqt/model.py 的 covariance components 接口增加了"
           "预先计算 Jacobian 的可选参数。\n")
    yield header + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    root = args.output
    selections, rep_raw, b_raw, cause, moments, ood, latency = collect(root)
    rep, b = aggregate(rep_raw, b_raw)
    covariance_count = sum(r["stage1_max_change"] == 0. for r in b_raw if r["variant"] != "Joint-E2E")
    assert covariance_count == 132
    # The two selected first-seed main ablations are hard-linked to the tuning result.
    all_a = sorted(root.glob("runs/*/*/A*/*/metrics.json"))
    unique_a = list({path.stat().st_ino: path for path in all_a}.values())
    stage_a = [read(p) for p in unique_a]
    assert len(stage_a) == 128
    stage_b = [r for r in b_raw if r["variant"] != "Const-Cov"]
    test_log = (root/"pytest.log").read_text()
    assert "30 passed" in test_log, test_log
    tables = root / "tables"
    tables.mkdir(exist_ok=True)
    write_csv(tables, "A1_pareto_grid", [dict(system=case.split("/")[0], mode=case.split("/")[1],
                                             damping=r["damping"], kl=r["kl"],
                                             selected=j==s["row"], pareto=j in s["frontier"], **r["val"])
                                        for case, s in selections.items() for j, r in enumerate(s["sweep"])])
    write_csv(tables, "A2_seeds", rep_raw)
    write_csv(tables, "A2_summary", numeric_aggregates(rep, ("system", "mode", "variant", "noise"), REP))
    write_csv(tables, "B_seeds", [
        {**{k:v for k, v in r.items() if k not in ("val", "train", "mse")},
         **{f"{partition}_{k}":v for partition in ("train", "val", "mse") for k, v in r[partition].items()}}
        for r in b_raw])
    write_csv(tables, "B_summary", numeric_aggregates(
        b, ("system", "mode", "variant", "fraction", "parameters"),
        ("train_nll", "val_nll", "gap", "phys_nll", "nmse_phys", "nmse_full", "mse_1", "mse_10", "seconds")))
    (tables / "C_alignment_and_bias.json").write_text(json.dumps(cause, indent=2, allow_nan=False))
    write_csv(tables, "D_moments", moments)
    write_csv(tables, "E_noise", ood)
    write_csv(tables, "E_latency", numeric_aggregates(
        latency, ("system", "mode", "device", "horizon", "seed", "n_runs", "params_total", "params_deployed"),
        ("rollout", "jacobians", "cov_prop", "total")))
    report = [
        *setup(root, stage_a, stage_b, "pytest 30 项全部通过，其中新增 10 项，既有 20 项。"),
        *exp_a(selections, rep), *exp_b(b), *exp_c(cause), *exp_d(moments), *exp_e(rep, moments, ood, latency),
    ]
    conclusions = root/"CONCLUSIONS.md"
    if conclusions.exists():
        report.append(conclusions.read_text(encoding="utf-8"))
    (root / "REPORT.md").write_text("\n".join(report), encoding="utf-8")
    print("Validated", len(rep_raw), "A metric rows,", len(b_raw), "B fits,", len(cause), "C conditions,",
          len(moments), "D rows,", len(ood), "E noise rows and", len(latency), "latency rows.")


if __name__ == "__main__":
    main()
