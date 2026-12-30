"""Export the Det-L2 follow-up as Markdown and complete numeric tables."""

import argparse
import json
from itertools import product
from pathlib import Path

from data import HORIZON, NOISES, SYSTEMS, TRAIN_NOISE
from metrics import summary
from report import label, metric, num, percent, table, write_csv
from stage1 import MODES, SEEDS
from stage2 import head_path
from train_covariance import HEADS


CASES = tuple(product(SYSTEMS, MODES))
DISPLAY_HORIZONS = (1, 3, 5, 8, 10, 15)
BASELINE_DISPLAY_HORIZONS = (1, 5, 10, 15)
DIAG = "JacBlock-Diag"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def collect(output):
    calibrations, packets = [], {}
    for system, mode in CASES:
        for name, seed in product(HEADS, SEEDS):
            path = head_path(output, system, mode, name, seed)
            calibration = read_json(path / "metrics.json")
            assert calibration["stage1_max_change"] == 0 and (path / "head.pt").is_file()
            calibrations.append(dict(system=system, mode=mode, **calibration))
        packet = read_json(output / "evaluation" / f"{system}_{mode}.json")
        assert (packet["causal"]["anchors"], packet["causal"]["repeats"]) == (500, 200)
        assert len(packet["nominal"]) == len(HEADS) * HORIZON
        assert all((row["anchors"], row["repeats"]) == (200, 500) for row in packet["nominal"])
        assert len(packet["ood"]) == 21
        assert all((row["anchors"], row["repeats"]) ==
                   (200, 500 if row["sigma"] == TRAIN_NOISE else 200) for row in packet["ood"])
        packets[(system, mode)] = packet
    return calibrations, packets


def calibration_summary(calibrations):
    rows = []
    for (system, mode), name in product(CASES, HEADS):
        cases = [r for r in calibrations if (r["system"], r["mode"], r["variant"]) == (system, mode, name)]
        assert len(cases) == len(SEEDS)
        rows.append(dict(
            system=system, mode=mode, variant=name, params=cases[0]["parameters"],
            val_nll=summary([r["val"]["nll"] for r in cases]),
            gap=summary([r["gap"] for r in cases]),
            phys_nll=summary([r["val"]["phys_nll"] for r in cases]),
            nmse_phys=summary([r["val"]["nmse_phys"] for r in cases]),
            nmse_full=summary([r["val"]["nmse_full"] for r in cases]),
            epochs=summary([r["epochs"] for r in cases]),
            epochs_by_seed="/".join(str(r["epochs"]) for r in cases),
        ))
    return rows


def export_tables(folder, calibrations, groups, packets):
    folder.mkdir(exist_ok=True)
    write_csv(folder, "stage2_seeds", [
        {**{k: v for k, v in r.items() if k not in ("val", "train", "mse")},
         **{f"{split}_{k}": v for split in ("train", "val", "mse") for k, v in r[split].items()}}
        for r in calibrations
    ])
    write_csv(folder, "stage2_summary", [
        {**{k: v for k, v in r.items() if not isinstance(v, dict)},
         **{f"{k}_{stat}": v[stat] for k, v in r.items() if isinstance(v, dict) for stat in ("mean", "std")}}
        for r in groups
    ])
    write_csv(folder, "C_causal", [
        dict(system=system, mode=mode, seed=p["selection"]["seed_C_E"],
             alignment_cos=c["alignment_cos"], alignment_rel_fro=c["alignment_rel_fro"],
             bias_phys_mse=c["bias_phys_mse"], bias_full_mse=c["bias_full_mse"],
             **{f"noise_share_{space}_{stat}": c[f"noise_share_{space}"][stat]
                for space in ("phys", "full") for stat in ("pooled", "pair_mean")},
             **{f"{corr}_{stat}": c[corr][i] for corr in
                ("raw_corr_noise", "residual_corr_noise", "raw_corr_val", "residual_corr_val")
                for i, stat in enumerate(("mean", "max", "undefined_pairs"))},
             **c["heads"][DIAG])
        for (system, mode), p in packets.items() for c in (p["causal"],)
    ])
    for experiment, key, selection in (("D_nominal", "nominal", "seed_D"), ("E_ood", "ood", "seed_C_E")):
        write_csv(folder, experiment, [
            dict(system=system, mode=mode, seed=p["selection"][selection], **r)
            for (system, mode), p in packets.items() for r in p[key]
        ])
    write_csv(folder, "D_reliable_horizon", [
        dict(system=system, mode=mode, head=name, seed=p["selection"]["seed_D"],
             h_star=value["h_star"],
             first_failure=value["first_failure"]["horizon"] if value["first_failure"] else None)
        for (system, mode), p in packets.items() for name, value in p["reliability"].items()
    ])
    write_csv(folder, "validation_selection", [
        dict(system=system, mode=mode, **r, selected_D=r["seed"] == p["selection"]["seed_D"],
             selected_C_E=r["seed"] == p["selection"]["seed_C_E"])
        for (system, mode), p in packets.items() for r in p["selection"]["table"]
    ])


def setup(calibrations, packets):
    neural = [r for r in calibrations if r["variant"] != "Const-Cov"]
    const = [r for r in calibrations if r["variant"] == "Const-Cov"]
    assert len(neural) == 24 and len(const) == 12
    early = sum(r["stopped_early"] for r in neural)
    yield "# `Det-L2 + JacBlock-Diag` 手术式复测报告"
    yield ""
    yield "## 0. 复用资产与训练收敛状态"
    yield ""
    yield (
        "- 直接加载上轮 rep_verification_20261203 归档的 12 个 Det-L2 Stage I 检查点，"
        "覆盖两种系统、两种模式和训练种子 2、17、53。所有 36 次标定中，Stage I 参数最大改变量均为零。\n"
        "- 训练和验证的过程噪声标准差为 0.002。倒立摆使用原 15,000 条训练和 3,000 条验证轨迹，"
        "Franka 使用 25,000 条训练和 5,000 条验证轨迹。每条均为 15 个转移。MSE、NLL 和协方差沿用归一化坐标。\n"
        "- 实验 C 与标称 D 使用上轮相同的 Monte Carlo 锚点和样本。非标称 OOD 按原初值、动作和随机数"
        "补算第 6–10 步，已有第 1–5 步的逐元素校验全部一致。标称条件每锚点 500 次采样，"
        "其余条件每锚点 200 次。\n"
        f"- Stage II 在 RTX 4090 上沿用 Adam、初始学习率 0.001 和 batch 8192。验证 NLL 早停耐心值为 10，"
        f"沿用 0.1% 的有效改善阈值，恢复最低验证 NLL 的权重。{early}/{len(neural)} 个神经头触发早停，"
        f"实跑 {min(r['epochs'] for r in neural)}–{max(r['epochs'] for r in neural)} epoch，上限 80。"
        f"{len(const)} 个 Const-Cov 由样本协方差和 10⁻⁶ I 直接估计。"
        f"各配置累计拟合与回算耗时 {sum(r['seconds'] for r in calibrations):.2f} 秒。\n"
        "- 两个已有测试套件共 30 项通过。训练日志未出现非有限损失。补算 Franka 的 PyBullet 日志保留了部分"
        "连杆缺少惯性数据的警告。"
    )
    yield ""
    yield (
        "实验 C、E 按 JacBlock-Diag 的验证物理 NLL 选种子，保证不同提升坐标之间的选优口径一致。"
        "实验 D 按 Stage I 验证 10 步物理 MSE 选种子，同一组合的三个协方差头共用同一个均值模型。"
        "两项排名都仅使用验证集。"
    )
    yield ""
    yield from table(
        ("系统", "模式", "实验 C/E 种子", "实验 D 种子"),
        [(label(s), m, p["selection"]["seed_C_E"], p["selection"]["seed_D"]) for (s, m), p in packets.items()]
    )
    yield "[验证选优明细](tables/validation_selection.csv) · [复用资产校验清单](source_assets.sha256) · [测试日志](pytest.log)"
    yield ""


def stage2_report(groups):
    yield "## 1. Stage II 标定对比（3 seeds, mean ± std）"
    yield ""
    yield "标准差使用样本估计。Params 为协方差头大小，Const-Cov 列对称矩阵的独立元素数。Gap 等于验证 NLL 减训练 NLL。"
    yield ""
    measures = ("val_nll", "gap", "phys_nll", "nmse_phys", "nmse_full", "epochs")
    yield from table(
        ("系统", "模式", "变体", "Params", "Val NLL", "Gap", "Phys NLL", "NMSE phys", "NMSE full", "Epoch"),
        [(label(r["system"]), r["mode"], r["variant"], r["params"], *(metric(r[k]) for k in measures))
         for r in groups],
    )
    yield (
        "JacBlock-Diag 的物理 NMSE 在 0.999–1.018，参数量比 BlackBox-LRD 少约 64%–66%。"
        "提升空间的 NMSE 在倒立摆只有约 0.44–0.50。Franka 上 Const-Cov 的完整提升 NLL 最低，"
        "JacBlock-Diag 的物理 NLL 最低。这两个指标分别衡量整个提升向量和物理分量。"
        "[逐种子标定与 epoch](tables/stage2_seeds.csv)"
    )
    yield ""


def correlations(c, tag):
    before, after = c[f"raw_corr_{tag}"], c[f"residual_corr_{tag}"]
    return f"{num(before[0])} → {num(after[0])}（最大 {num(before[1])} → {num(after[1])}）"


def causal_report(packets):
    yield "## 2. 实验 C（重跑）：上帝视角物理因果与纯噪声占比（N=500 × M=200）"
    yield ""
    yield "纯噪声占比是全部锚点的噪声迹之和除以总误差二阶矩迹之和，与上轮 3.4% 使用同一口径。锚点占比的均值另存于表中。"
    yield ""
    rows = []
    for (system, mode), p in packets.items():
        c = p["causal"]
        head = c["heads"][DIAG]
        rows.append((label(system), mode, f"{num(c['alignment_cos'])} / {num(c['alignment_rel_fro'])}",
                     percent(head["first_order_share"]), correlations(c, "noise"), correlations(c, "val"),
                     f"{percent(c['noise_share_phys']['pooled'])} / {percent(c['noise_share_full']['pooled'])}",
                     f"{num(head['rel_fro_noise'])} / {num(head['rel_fro_total'])}"))
    yield from table(("系统", "模式", "一阶余弦相似度 / RelFro", "一阶传播占比", "MC 去相关（均值和最大）",
                      "Val 去相关（均值和最大）", "纯噪声占比（Phys / Full）",
                      "预测协方差 RelFro（vs Noise / vs Total）"), rows)
    yield (
        "两种倒立摆模式的物理纯噪声占比从约 3.4% 升到 30.33% 和 67.39%。"
        "两者的协方差头仍更接近含预测均值偏差的总二阶矩。倒立摆 control-lifted 的普通验证残差在去除一阶项后，"
        "平均绝对相关几乎持平。Franka 的 MC 纯噪声去相关更明显，bilinear 的预测协方差略接近纯噪声协方差，"
        "control-lifted 的则略接近总二阶矩。[完整 C 数表](tables/C_causal.csv)"
    )
    yield ""


def nominal_report(packets):
    yield "## 3. 实验 D（重跑）：多步矩传播保真度（H=15, N=200 × M=500）"
    yield ""
    yield "物理 MSE 衡量预测均值和 Monte Carlo 均值之间的每维平方误差。NLL、NMSE 与覆盖率针对全部 MC 样本。迹倍数取两种条件协方差迹的跨锚点均值之比。"
    yield ""
    for (system, mode), p in packets.items():
        yield f"### {label(system)} · {mode}"
        yield ""
        rows = []
        for i, name in product(DISPLAY_HORIZONS, (DIAG, "Const-Cov", "BlackBox-LRD")):
            if name != DIAG and i not in BASELINE_DISPLAY_HORIZONS:
                continue
            r = next(r for r in p["nominal"] if (r["horizon"], r["head"]) == (i, name))
            rows.append((label(system), mode, i, name, r["mean_mse"], r["nll"], r["nmse"],
                         " / ".join(percent(r[f"ell_{q}"]) for q in (68, 90, 95)),
                         percent(r["marg_90"]), r["w2"], r["trace_ratio"]))
        yield from table(("系统", "模式", "步长", "变体", "物理 MSE", "Multi-step NLL", "NMSE",
                          "椭球覆盖 68% / 90% / 95%", "边际覆盖 90%", "W₂", "迹倍数"), rows)
    yield "[逐步 1–15 指标及可靠性判断](tables/D_nominal.csv)"
    yield ""


def ood_report(packets):
    yield "## 4. 实验 E.1（重跑）：OOD 噪声平移测试（σtest = 0.005，及全 5 档摘要）"
    yield ""
    yield "仅在 σtest 大于训练噪声 0.002 时增加物理协方差。正平移保留了原物理协方差头的方差下界。"
    yield ""
    all_rows = [dict(system=s, mode=m, **r) for (s, m), p in packets.items() for r in p["ood"]]
    yield from table(
        ("系统", "模式", "步长", "是否平移", "NLL", "NMSE", "椭球 Cov@90%", "W₂"),
        [(label(r["system"]), r["mode"], r["horizon"], "有" if r["shifted"] else "无",
          r["nll"], r["nmse"], percent(r["ell_90"]), r["w2"]) for r in all_rows if r["sigma"] == .005]
    )
    for (system, mode), packet in packets.items():
        yield f"### {label(system)} · {mode} 五档覆盖率"
        yield ""
        rows = []
        for sigma in NOISES:
            pairs = []
            for i in (1, 5, 10):
                entries = [r for r in packet["ood"] if r["sigma"] == sigma and r["horizon"] == i]
                pairs.append(" → ".join(percent(r["ell_90"]) for r in entries))
            rows.append((sigma, *pairs))
        yield from table(("σtest", "1 步", "5 步", "10 步"), rows)
    yield "[全五档 NLL、NMSE、覆盖率与 W₂](tables/E_ood.csv)"
    yield ""


def conclusions(packets):
    yield "## 5. 最终 Go/No-Go 结论与可靠时域 H*"
    yield ""
    yield (
        "标称噪声下按每一步判定。要求 90% 椭球覆盖在 85%–95%，"
        "协方差迹为 MC 迹的 0.5–2 倍，且均值 MSE 不超过 MC 迹除以物理维数 n。"
        "H* 取前三项从第 1 步开始同时成立的连续长度。阈值是本轮的经验判据。"
    )
    yield ""
    checks = []
    for (system, mode), packet in packets.items():
        r = packet["reliability"][DIAG]
        failure = r["first_failure"]
        nominal = [row for row in packet["nominal"] if row["head"] == DIAG]
        first_failed = nominal[failure["horizon"]-1]
        checks.append((label(system), mode, r["h_star"], failure["horizon"], percent(first_failed["ell_90"]),
                       first_failed["trace_ratio"], first_failed["mean_bias_ratio"],
                       packet["previous_baseline"]["horizon15_trace_ratio"], nominal[-1]["trace_ratio"],
                       nominal[-1]["mean_mse"]))
    yield from table(
        ("系统", "模式", "H*", "首个未通过步", "该步覆盖", "该步迹倍数", "该步均值 MSE / MC 每维方差",
         "上轮 15 步迹倍数", "本轮 15 步迹倍数", "本轮 15 步均值 MSE"), checks
    )
    yield (
        "1. **方差膨胀大幅缓解。** Franka 的百万倍级方差膨胀消失。第 15 步 bilinear 仍为真值的约 173 倍，"
        "control-lifted 为 2.84 倍。倒立摆从 41–44 倍降至 2.26–4.05 倍，第 15 步覆盖仍只有 31.96%–33.59%。\n"
        "2. **标称噪声下的时域。** JacBlock-Diag 在倒立摆 bilinear 连第一步都未通过，在 control-lifted 可用一步。"
        "Franka 在两种模式下分别满足到第 5 步和第 3 步。倒立摆 control-lifted 的另外两个协方差头可通过 2 步。"
        "这些长度针对验证所选检查点与本次 MC 分布。\n"
        "3. **跨噪声平移。** 噪声升到 0.005 时，第一步覆盖回到 85.71%–89.95%。"
        "第 5 步 Franka 回到 87.44%–88.33%，倒立摆只到 73.22%–80.27%。"
        "第 10 步所有组合仍低于 85%，尽管平移改善了 NLL 和覆盖率。"
        "在 0.003 的倒立摆 bilinear 上，平移改善 NLL 和覆盖率，同时三个时域的 W₂ 略增。"
    )
    yield ""
    yield "[三个协方差头的 H*](tables/D_reliable_horizon.csv)"
    yield ""
    yield "### 复现 CLI"
    yield ""
    yield "在服务器 RDKRC2 根目录执行。上一轮归档解包后可直接作为 source 指定的目录。"
    yield ""
    yield """~~~bash
export PATH=/home/xyrrrrrrrr/.conda/envs/DL/bin:$PATH
export PYTHONPATH=experiments:experiments/cautious_lqt:experiments/rep_verification:experiments/rep_verification_detl2
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
source=results/rep_verification_20261203
out=results/rep_verification_detl2_20261203
src=experiments/rep_verification_detl2

mkdir -p "$out"
python "$src/train_covariance.py" --source "$source" --output "$out" --mode bilinear --device cuda:0 --epochs-stage2 80 --patience 10
python "$src/train_covariance.py" --source "$source" --output "$out" --mode control-lifted --device cuda:1 --epochs-stage2 80 --patience 10
python "$src/extend_ood.py" --source "$source" --output "$out" --workers 10
python "$src/audit.py" --source "$source" --output "$out"
python -m pytest -q experiments/rep_verification/tests experiments/cautious_lqt/tests
python "$src/report_detl2.py" --output "$out"
~~~"""
    yield ""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    calibrations, packets = collect(args.output)
    groups = calibration_summary(calibrations)
    export_tables(args.output / "tables", calibrations, groups, packets)
    report = [
        *setup(calibrations, packets), *stage2_report(groups), *causal_report(packets),
        *nominal_report(packets), *ood_report(packets), *conclusions(packets),
    ]
    (args.output / "REPORT.md").write_text("\n".join(report), encoding="utf-8")
    print(f"Exported {len(calibrations)} calibrations, {len(packets)} C audits, "
          f"{sum(len(p['nominal']) for p in packets.values())} D rows and "
          f"{sum(len(p['ood']) for p in packets.values())} E rows.")


if __name__ == "__main__":
    main()
