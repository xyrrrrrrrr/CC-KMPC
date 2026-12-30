"""Render the verification tables in Chinese Markdown from the audited CSVs."""
import argparse
import json
from pathlib import Path

import pandas as pd


MODE = {"bilinear": "双线性", "control-lifted": "控制提升"}
SYSTEM = {"pendulum": "倒立摆", "franka": "Franka"}


def method(name):
    return name.replace("JacBlock-LRD-q3", "JacBlock-LRD ($q_x=3$)")


def markdown(headers, rows):
    header = "| " + " | ".join(headers) + " |"
    rule = "| " + " | ".join("---" for _ in headers) + " |"
    return "\n".join([header, rule, *("| " + " | ".join(map(str, row)) + " |" for row in rows)])


def gate_rows(frame):
    for (system, mode, seed), group in frame[frame.selected].groupby(["system", "mode", "model_seed"]):
        r = group.iloc[0]
        result = f"{group.passed.sum()}/{len(group)}"
        result += (f"，末 20 步 MSE {group['tail'].mean():.3g}" if system == "pendulum"
                   else f"，Eight RMSE {r.rmse_m:.6f} m")
        yield [SYSTEM[system], MODE[mode], seed, f"{r.val_mse10:.6g}", f"{r.rho_sim:.6f}", result]


def val_rows(frame):
    for r in frame.sort_values(["system", "mode", "method"], ascending=[False, True, True]).to_dict("records"):
        values = [f"{r[metric+'_mean']:.3f} ± {r[metric+'_sd']:.3f}"
                  for metric in ("nll", "phys_nll", "nmse_phys", "nmse_full")]
        name = "JacBlock-LRD ($q_x=2$)" if r["system"] == "franka" and r["method"] == "JacBlock-LRD" else method(r["method"])
        yield [SYSTEM[r["system"]], MODE[r["mode"]], name, r["parameters"], *values]


def zone_rows(frame):
    frame = frame[frame.sigma.eq(.001) & frame.scenario.isin(["1A", "eight-2B", "star-2B"])]
    for (system, scenario, mode, name), rows in frame.groupby(["system", "scenario", "mode", "method"], sort=False):
        local = rows.set_index("side")
        quiet, noisy = (local.loc[side] for side in ("quiet", "noisy"))
        label = "JacBlock-LRD ($q_x=2$)" if system == "franka" and name == "JacBlock-LRD" else method(name)
        yield [f"{SYSTEM[system]} {scenario}", MODE[mode], label,
               f"{quiet.nmse_mean:.3f} / {quiet.cov90_mean:.2f}%",
               f"{noisy.nmse_mean:.3f} / {noisy.cov90_mean:.2f}%",
               f"{quiet.std_error_pct_mean:.2f}% / {noisy.std_error_pct_mean:.2f}%"]


def grid_rows(frame):
    for (scenario, mode, sigma, name), rows in frame.groupby(["scenario", "mode", "sigma", "method"], sort=False):
        row = rows[rows.best_for.eq("rmse")].iloc[0]
        quiet = rows[rows.best_for.eq("quiet_rmse")].iloc[0]
        yield [scenario, MODE[mode], f"{sigma:.3f}", method(name), f"{row.kappa:g}",
               f"{row.noisy_risk_pct:.3f}", f"{row.quiet_rmse:.6f}", f"{row.rmse:.6f}",
               f"{quiet.quiet_rmse:.6f} ($\\kappa={quiet.kappa:g}$)"]


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, required=True)
    out = cli.parse_args().output
    tables = out / "tables"

    def read(name):
        return pd.read_csv(tables / f"{name}.csv")

    truth = json.loads((out / "wall_design.json").read_text())
    baseline = read("wall_closed_primary")
    pend = baseline[baseline.system.eq("pendulum")]
    franka = baseline[baseline.system.eq("franka")]
    best = read("wall_best_below_5")
    phases = []
    for name, data in truth.items():
        if name == "1A":
            q, n = (data["summaries"][s]["std"] for s in ("quiet", "noisy"))
            e1 = e2 = "—"
        else:
            quiet, noisy = (data["faces"][data[side]] for side in ("quiet", "noisy"))
            q, n = quiet["std"], noisy["std"]
            e1, e2 = f"{quiet['abs_diag_error_pct']:.2f}%", f"{noisy['abs_diag_error_pct']:.2f}%"
        phases.append([name, f"{q*1000:.3f}", f"{n*1000:.3f}", f"{n/q:.2f}", e1, e2])
    names = ["模式", r"$\sigma_v$", "控制器", "强扰动墙越界率 (%)", "安静墙越界率 (%)"]
    grid_names = ["场景", "模式", r"$\sigma_v$", "方法", r"全程最优 $\kappa$", "强墙风险 (%)",
                  "此点安静墙 RMSE", "全程最小 RMSE", "安静墙最小 RMSE"]
    contents = {
        "truth": markdown(["场景", "安静墙标准差", "强扰动墙标准差", "强/弱倍数", "安静墙对角化误差",
                           "强扰动墙对角化误差"], phases),
        "gate": markdown(["系统", "模式", "训练种子", "归一化验证 10 步 MSE", r"$\rho_{\mathrm{sim}}$",
                          "零噪声 Step 0"], gate_rows(read("zero_gate"))),
        "val": markdown(["系统", "模式", "变体", "Params", "Val NLL", "Phys NLL",
                         r"$\mathrm{NMSE}_{\mathrm{phys}}$", r"$\mathrm{NMSE}_{\mathrm{full}}$"],
                        val_rows(read("stage2_summary"))),
        "wall_cal": markdown(["系统", "模式", "变体", "Quiet NMSE / Cov@90%",
                              "Noisy NMSE / Cov@90%", "5 步法向标准差相对误差 (Quiet / Noisy)"],
                             zone_rows(read("wall_scores_summary"))),
        "pend": markdown(names + ["最大越界 (rad)", "安静墙 RMSE (rad)", "全程 RMSE (rad)"], [
            [MODE[row.mode], f"{row.sigma:.3f}", method(row.method), f"{row.noisy_risk_pct:.3f}",
             f"{row.quiet_risk_pct:.3f}", f"{row.worst_depth:.6f}", f"{row.quiet_rmse:.6f}", f"{row.rmse:.6f}"]
            for row in pend.itertuples(index=False)]),
        "franka": markdown(["任务", *names, "内部段 RMSE (m)", "全程 RMSE (m)"], [
            [row.scenario, MODE[row.mode], f"{row.sigma:.3f}", method(row.method), f"{row.noisy_risk_pct:.3f}",
             f"{row.quiet_risk_pct:.3f}", f"{row.interior_rmse:.6f}", f"{row.rmse:.6f}"]
            for row in franka.itertuples(index=False)]),
        "pend_grid": markdown(grid_names, grid_rows(best[best.system.eq("pendulum")])),
        "franka_grid": markdown(grid_names, grid_rows(best[best.system.eq("franka")])),
        "timing": markdown(["模式", "协方差头", "Rollout+Jac+Cov (ms)", "QP 组装+求解 (ms)",
                            "总耗时 Mean ± SD / P95 (ms)"], [
            [MODE[row.mode], method(row.method), f"{row.rollout_ms:.3f}", f"{row.qp_ms:.3f}",
             f"{row.total_mean:.3f} ± {row.total_sd:.3f} / {row.p95:.3f}"]
            for row in read("timing").itertuples(index=False)]),
    }
    (out / "report_tables.json").write_text(json.dumps(contents, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
