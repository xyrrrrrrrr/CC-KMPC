"""Data-driven Phase 4 panels; every exported statistic retains its source."""

import csv
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
import yaml

COLORS={"CC-KMPC":"#0072B2","Det-KMPC":"#555555","Det-KMPC+Filter":"#E69F00"}
METHODS=("JacBlock","DiagCov","BB-Chol","ConstCov","E2E-NLL","DK-Ensemble")


def read(path):
    return json.loads(Path(path).read_text())


def csv_save(path,rows):
    if not rows:return
    keys=list(dict.fromkeys(k for row in rows for k in row))
    with Path(path).open("w",newline="") as stream:
        writer=csv.DictWriter(stream,keys);writer.writeheader();writer.writerows(rows)


def save(fig,out,name):
    fig.savefig(out/(name+".pdf"),bbox_inches="tight")
    fig.savefig(out/(name+".png"),dpi=300,bbox_inches="tight")
    plt.close(fig)


def moments(values,length):
    """Use available prefixes, retaining the per-step number of observations."""
    array=np.full((len(values),length),np.nan)
    for i,value in enumerate(values):array[i,:min(length,len(value))]=value[:length]
    count=np.isfinite(array).sum(0)
    mean=np.divide(np.nansum(array,0),count,out=np.full(length,np.nan),where=count>0)
    variance=np.divide(np.nansum((array-mean)**2,0),count,out=np.full(length,np.nan),where=count>0)
    return mean,np.sqrt(variance),count


def dimension_panel(root,out):
    rows=read(root/"results/duffing_independent_dimensions/curvature_all.json")
    assert len(rows)==240 and all(r["independent_training"] for r in rows)
    csv_save(out/"duffing_independent_dimension_audit.csv",rows)
    hs=[6,12,22,42];seeds=[11,23,37]
    fig,axes=plt.subplots(1,3,figsize=(9.5,2.7),constrained_layout=True)
    for ax,metric,label in zip(axes[:2],("amplification","unit_variance_coordinate_amplification"),
            ("Raw coordinate amplification","Unit-variance coordinate amplification")):
        values=np.asarray([[np.mean([r[metric] for r in rows if r["h"]==h and r["seed"]==seed and r["sigma"]==.01])
                            for seed in seeds] for h in hs])
        ax.errorbar(hs,values.mean(1),yerr=values.std(1),fmt="o-",color="#0072B2",capsize=3,markersize=3)
        ax.scatter(np.repeat(hs,3),values.ravel(),s=10,color="#0072B2",alpha=.35)
        ax.set(xlabel="Independently trained dimension h",ylabel=label,xticks=hs)
    axes[0].axhline(1,color="#777777",ls="--",lw=.8)
    sigmas=sorted({r["sigma"] for r in rows})
    for h,color in zip(hs,("#0072B2","#009E73","#E69F00","#D55E00")):
        values=[np.mean([r["tangent_remainder_second_moment"] for r in rows if r["h"]==h and r["sigma"]==s]) for s in sigmas]
        axes[2].loglog(sigmas,values,"o-",color=color,label="h=%d"%h,markersize=3)
    anchor=np.mean([r["tangent_remainder_second_moment"] for r in rows if r["h"]==22 and r["sigma"]==.01])
    axes[2].loglog(sigmas,anchor*(np.asarray(sigmas)/.01)**4,"--",color="#555555",lw=1,label=r"$\sigma^4$ guide")
    axes[2].set(xlabel="Physical noise standard deviation",ylabel="Tangent remainder second moment")
    axes[2].legend(ncol=2,fontsize=6)
    save(fig,out,"q1_independent_dimensions_raw_and_scaled")


def calibration_panel(rows,out):
    fig,axes=plt.subplots(2,2,figsize=(6.9,5.0),constrained_layout=True)
    colors=("#0072B2","#009E73","#E69F00","#CC79A7","#D55E00","#555555")
    for col,system in enumerate(("duffing","pendulum")):
        for method,color in zip(METHODS,colors):
            selected=[r for r in rows if r["system"]==system and r["mode"]=="control-lifted" and r["method"]==method]
            hs=sorted({r["horizon"] for r in selected})
            for row,metric,scale in ((0,"rmse",1),(1,"physical_picp95",100)):
                groups=[[r[metric]*scale for r in selected if r["horizon"]==h] for h in hs]
                axes[row,col].errorbar(hs,[np.mean(a) for a in groups],yerr=[np.std(a) for a in groups],
                    fmt="o-",color=color,markersize=3,capsize=2,label=method)
        axes[0,col].set(title=system.capitalize()+" / Control-Lifted",ylabel="Physical prediction RMSE")
        axes[1,col].axhline(95,color="#7E5734",ls="--",lw=1)
        axes[1,col].set(xlabel="Prediction horizon",ylabel="Physical marginal PICP95 (%)",ylim=(0,102))
    handles,labels=axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc="outside lower center",ncol=3,frameon=False)
    save(fig,out,"q1_calibration_and_prediction")
    lines=[r"\begin{tabular}{lllrrr}",r"\toprule",r"System & Mode & Method & RMSE & NLL & PICP95 (\%) \\",r"\midrule"]
    for system in ("duffing","pendulum"):
        for mode in ("control-lifted","bilinear"):
            for method in METHODS:
                a=[r for r in rows if (r["system"],r["mode"],r["method"],r["horizon"])==(system,mode,method,10)]
                lines.append("%s & %s & %s & %.5f & %.3f & %.2f \\\\"%(system,mode,method,
                    np.mean([r["rmse"] for r in a]),np.mean([r["physical_nll"] for r in a]),100*np.mean([r["physical_picp95"] for r in a])))
    (out/"q1_physical_10_step.tex").write_text("\n".join(lines+[r"\bottomrule",r"\end{tabular}"])+"\n")


def dare_panel(data,cfg,out):
    rows=[];fig,axes=plt.subplots(2,2,figsize=(6.9,4.7),constrained_layout=True)
    for col,system in enumerate(("duffing","pendulum")):
        for row,mode in enumerate(("control-lifted","bilinear")):
            folder=data/"scalar/diagnostics"/(system+"_"+mode)
            rows.extend(read(folder/"dare.json"));ax=axes[row,col]
            with np.load(folder/"dare_trajectories.npz") as arrays:
                for terminal,color,style in (("manifold","#0072B2","-"),("full","#7E5734","--")):
                    label=terminal
                    for name in arrays.files:
                        if "_"+terminal+"_" not in name or name.endswith("_H1"):continue
                        norm=np.linalg.norm(arrays[name],axis=-1)
                        ax.semilogy(np.arange(len(norm))*cfg["systems"][system]["dt"],np.maximum(norm,1e-14),
                            color=color,ls=style,alpha=.7,lw=.9,label=label);label="_nolegend_"
            ax.set(title=system.capitalize()+" / "+mode,xlabel="Time (s)",ylabel="Physical state norm")
            ax.legend(fontsize=7)
    csv_save(out/"dare.csv",rows);save(fig,out,"q1_reencoded_dare_all_training_seeds")


def ellipse_panel(data,cfg,out):
    from envs import ScalarPlant,bounded_noise
    from models import NumpyModel,NumpyCovariance
    from training import load_mean,load_head
    folder=data/"scalar/models/duffing/control-lifted/11"
    mean=load_mean(folder/"mean.pt");model=NumpyModel(mean)
    head=NumpyCovariance(load_head(folder,mean,"JacBlock",cfg));plant=ScalarPlant("duffing",cfg["systems"]["duffing"])
    rng=np.random.default_rng(2026120601);noise=bounded_noise(rng,(4096,2),plant.config["train_sigma"])
    fig,axes=plt.subplots(2,2,figsize=(6.9,5.1),constrained_layout=True);records=[]
    for ax,x in zip(axes.ravel(),np.array([[0,0],[.25,-.3],[.6,.5],[-.8,.2]])):
        u=np.zeros(1);z=model.lift(x);prediction=model.predict(z,u)
        residual=plant.step(x,u)+noise-prediction[:2];cov,_=head.evaluate(model,z,u,prediction)
        ax.scatter(residual[::16,0],residual[::16,1],s=3,alpha=.22,color="#777777")
        for center,matrix,color,label in ((np.zeros(2),cov[:2,:2],"#0072B2","Predicted Gaussian 95%"),
                (residual.mean(0),np.cov(residual,rowvar=False),"#D55E00","Empirical Gaussian 95%")):
            eigen,basis=np.linalg.eigh(matrix);widths=2*np.sqrt(5.991464547*np.maximum(eigen[::-1],0))
            angle=np.degrees(np.arctan2(basis[1,-1],basis[0,-1]))
            ax.add_patch(Ellipse(center,*widths,angle=angle,fill=False,lw=1.3,color=color,label=label))
        ax.set(title="q=%.2f, dq=%.2f"%tuple(x),xlabel="Position prediction residual",ylabel="Velocity prediction residual")
        ax.set_aspect("equal",adjustable="datalim");ax.legend(fontsize=6)
        records.append(dict(state=x.tolist(),input=u.tolist(),sigma=plant.config["train_sigma"],samples=4096,
            predicted_covariance=cov[:2,:2].tolist(),empirical_covariance=np.cov(residual,rowvar=False).tolist(),empirical_mean=residual.mean(0).tolist()))
    (out/"duffing_covariance_ellipse_data.json").write_text(json.dumps(records,indent=2)+"\n")
    save(fig,out,"q1_duffing_physical_covariance_ellipses")


def trace_path(data,task,method,multiplier,seed):
    if task=="pendulum":return data/"scalar/traces/control-lifted"/("%s_%gx_%d.npz"%(method,multiplier,seed))
    return data/"panda/traces/control-lifted"/task/("%s_%gx_%d.npz"%(method,multiplier,seed))


def closed_loop_panels(data,scalar_cfg,panda_cfg,out):
    fig,axes=plt.subplots(2,3,figsize=(10,4.7),constrained_layout=True);records=[]
    phase,phase_ax=plt.subplots(figsize=(3.5,3.0),constrained_layout=True)
    for col,task in enumerate(("pendulum","eight","star")):
        settings=scalar_cfg["systems"]["pendulum"] if col==0 else panda_cfg["selected_tasks"][task]
        low,high=np.asarray(settings["safe_low"]),np.asarray(settings["safe_high"])
        center=(low+high)/2;half=(high-low)/2;steps=500 if col==0 else 1000
        seeds=range(2001,2051) if col==0 else range(2101,2151);index=0 if col==0 else 1
        for method,color in COLORS.items():
            states=[];ratios=[];reference=None
            for seed in seeds:
                with np.load(trace_path(data,task,method,1,seed)) as a:
                    x=a["states"][1:];reference=a["reference"]
                    states.append(x[:,index]);ratios.append(np.max(np.abs((x-center)/half),axis=1))
                    if col==0 and seed==2001:phase_ax.plot(x[:,0],x[:,1],color=color,lw=.9,label=method)
            for row,values,metric in ((0,states,"physical_angle"),(1,ratios,"maximum_normalized_boundary_ratio")):
                avg,sd,count=moments(values,steps);time=np.arange(1,steps+1)*.02
                axes[row,col].plot(time,avg,color=color,lw=1,label=method)
                axes[row,col].fill_between(time,avg-sd,avg+sd,color=color,alpha=.1,linewidth=0)
                records.extend(dict(task=task,method=method,metric=metric,time_s=t,mean=m,std=s,observations=int(n))
                    for t,m,s,n in zip(time,avg,sd,count))
            if method=="CC-KMPC":axes[0,col].plot(np.arange(min(steps+1,len(reference)))*.02,reference[:steps+1,index],color="#7E5734",ls=":",lw=1,label="Reference")
        axes[0,col].axhline(high[index],color="#333333",ls="--",lw=.7)
        axes[0,col].axhline(low[index],color="#333333",ls="--",lw=.7)
        axes[1,col].axhline(1,color="#333333",ls="--",lw=.7)
        axes[0,col].set(title=task.capitalize()+" / 1x",ylabel="Angle (rad)" if col==0 else "Joint 2 angle offset (rad)")
        axes[1,col].set(xlabel="Time (s)",ylabel="Maximum normalized wall ratio")
    handles,labels=axes[0,0].get_legend_handles_labels();fig.legend(handles,labels,loc="outside lower center",ncol=4,frameon=False)
    save(fig,out,"q2_tracking_and_boundary_50_seed_profiles");csv_save(out/"q2_profile_statistics.csv",records)
    limits=scalar_cfg["systems"]["pendulum"]
    for x in (limits["safe_low"][0],limits["safe_high"][0]):phase_ax.axvline(x,color="#333333",ls="--",lw=.7)
    for y in (limits["safe_low"][1],limits["safe_high"][1]):phase_ax.axhline(y,color="#333333",ls="--",lw=.7)
    phase_ax.set(title="Pendulum / predeclared seed 2001 / 1x",xlabel="Angle (rad)",ylabel="Angular velocity (rad/s)");phase_ax.legend(fontsize=6)
    save(phase,out,"q2_pendulum_phase_plane_seed2001")


PRINT_STYLE = {
    "font.family": "DejaVu Sans",
    "mathtext.fontset": "dejavusans",
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 10,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.6,
    "axes.grid": False,
    "pdf.fonttype": 42,
}


def save_print_figure(fig, out, name):
    for extension in ("pdf", "png"):
        fig.savefig(out / f"{name}.{extension}", dpi=400, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)


def ood_trace_records(data, scalar_cfg, panda_cfg):
    """Compute physical covariance traces from the original paired trajectories."""
    records = []
    for task in ("pendulum", "eight", "star"):
        if task == "pendulum":
            plant = scalar_cfg["systems"]["pendulum"]
            sigma, dt, steps = plant["train_sigma"], plant["dt"], plant["evaluation_steps"]
            seeds = range(2001, 2051)
        else:
            plant = panda_cfg["systems"]["franka"]
            sigma, dt, steps = panda_cfg["selected_tasks"][task]["sigma"], plant["dt"], 1000
            seeds = range(2101, 2151)
        for multiplier in (1.5, 2, 3):
            values = []
            for seed in seeds:
                with np.load(trace_path(data, task, "CC-KMPC", multiplier, seed)) as arrays:
                    diagonal = (arrays["shift_diagonal"] if "shift_diagonal" in arrays
                                else np.diagonal(arrays["shift"], axis1=-2, axis2=-1))
                    values.append(diagonal.sum(axis=-1))
            mean, sd, count = moments(values, steps)
            true_trace = diagonal.shape[-1] * (multiplier**2 - 1) * sigma**2
            for t, avg, spread, n in zip(np.arange(steps) * dt, mean, sd, count):
                records.append(dict(task=task, noise_multiplier=multiplier, time_s=t,
                                    trace_mean=avg, trace_std=spread, observations=int(n),
                                    true_trace=true_trace))
    return records


@plt.rc_context(PRINT_STYLE)
def plot_ood_trace(rows, out, single_column=False):
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator

    size = (3.5, 5.1) if single_column else (7.1, 2.62)
    shape = (3, 1) if single_column else (1, 3)
    fig, axes = plt.subplots(*shape, figsize=size, layout="constrained")
    fig.get_layout_engine().set(w_pad=0.025, h_pad=0.025)
    styles = {1.5: "#0072B2", 2: "#00816A", 3: "#C44900"}
    scale = 1e4
    for ax, task, title in zip(axes, ("pendulum", "eight", "star"),
                               ("Inverted pendulum", "Panda Eight", "Panda Star")):
        for multiplier, color in styles.items():
            group = sorted((r for r in rows if r["task"] == task and float(r["noise_multiplier"]) == multiplier),
                           key=lambda r: float(r["time_s"]))
            time = np.array([float(r["time_s"]) for r in group])
            mean = scale * np.array([float(r["trace_mean"]) for r in group])
            sd = scale * np.array([float(r["trace_std"]) for r in group])
            ax.fill_between(time, np.maximum(mean - sd, 0), mean + sd, color=color, alpha=0.11, linewidth=0)
            ax.axhline(scale * float(group[0]["true_trace"]), color=color, ls=(0, (4, 3)), lw=0.95)
            ax.plot(time, mean, color=color, lw=1.25)
        ax.set(title=title, ylim=(0, None), xlim=(0, round(time[-1])))
        ticks = np.linspace(0, round(time[-1]), 5)
        ax.set_xticks(ticks, [f"{tick:g}" for tick in ticks])
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
        ax.grid(axis="y", lw=0.45, color="#d9dde0")
        ax.set_axisbelow(True)

    fig.supylabel(r"Excess covariance trace ($\times 10^{-4}$)", fontsize=10)
    axes[-1 if single_column else 1].set_xlabel("Time (s)")
    handles = [Line2D([], [], color=color, lw=1.8, label=f"{m:g}×") for m, color in styles.items()]
    handles.extend((Line2D([], [], color="#252525", lw=1.25,
                           label=r"$\mathrm{Tr}(\Delta\hat{\Sigma}_{v,k})$"),
                    Line2D([], [], color="#252525", ls=(0, (4, 3)), lw=1,
                           label=r"$\mathrm{Tr}(\Delta\Sigma_v)$")))
    if single_column:
        handles = [handles[i] for i in (0, 3, 1, 4, 2)]
    fig.legend(handles=handles, loc="outside lower center", ncol=3 if single_column else 5,
               frameon=False, fontsize=9.5, handlelength=2, columnspacing=1.05)
    suffix = "_single_column" if single_column else ""
    save_print_figure(fig, out, "q3_ood_online_covariance_tracking" + suffix)


def ood_panel(data, scalar_cfg, panda_cfg, out):
    rows = ood_trace_records(data, scalar_cfg, panda_cfg)
    csv_save(out / "ood_trace_1p5_2_3_time_statistics.csv", rows)
    plot_ood_trace(rows, out)
    plot_ood_trace(rows, out, single_column=True)


@plt.rc_context(PRINT_STYLE)
def plot_sensitivity(rows, out):
    from matplotlib.ticker import NullLocator

    fig, axes = plt.subplots(2, 4, figsize=(7.1, 2.73), sharex="col", layout="constrained")
    fig.get_layout_engine().set(w_pad=0.035, h_pad=0.041)
    columns = (("horizon", r"Horizon $H$", (1, 5, 8, 10)),
               ("risk", r"Risk level $\epsilon_\ell$", (0.01, 0.05, 0.1)),
               ("alpha", r"EWMA factor $\alpha_{\mathrm{ewma}}$", (0.005, 0.02, 0.1)),
               ("quantile", "Quantile", ("gaussian", "cantelli")))
    modes = (("control-lifted", "#0072B2", "-", "o"), ("bilinear", "#865930", "--", "s"))
    for col, (axis, title, values) in enumerate(columns):
        numeric = axis != "quantile"
        x = values if numeric else (0, 1)
        for row, metric in enumerate(("violation_pct", "rmse")):
            ax = axes[row, col]
            for mode, color, linestyle, marker in modes:
                scores = {(float(r["value"]) if numeric else r["value"]): float(r[metric])
                          for r in rows if r["axis"] == axis and r["mode"] == mode}
                ax.plot(x, [scores[value] for value in values], color=color, label=mode,
                        linestyle=linestyle, marker=marker, markersize=3.7, lw=1.35)
            if axis in ("risk", "alpha"):
                ax.set_xscale("log")
                ax.xaxis.set_minor_locator(NullLocator())
            ax.set_xticks(x, [f"{v:g}" for v in values] if numeric else values)
            ax.margins(x=0.10 if numeric else 0.28)
            ax.grid(axis="y", lw=0.45, color="#d9dde0")
            ax.set_axisbelow(True)
            if row == 0:
                ax.set_title(title, pad=4)
                ax.set(ylim=(0, 94) if col == 0 else (0, 16),
                       yticks=[0, 40, 80] if col == 0 else [0, 5, 10, 15])
            else:
                ax.set(ylim=(0, 2.65) if col == 0 else (0.14, 0.265),
                       yticks=[0, 1, 2] if col == 0 else [0.15, 0.20, 0.25])
    axes[0, 0].set_ylabel("Violation (%)")
    axes[1, 0].set_ylabel("Physical tracking\nRMSE", fontsize=9.5)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=2, frameon=False,
               fontsize=9.5, handlelength=2.5, columnspacing=1.8)
    save_print_figure(fig, out, "q3_pendulum_50_seed_sensitivity")


def sensitivity_panel(data, out):
    rows = []
    for path in sorted((data / "scalar").glob("sensitivity_*.json")):
        rows.extend(read(path))
    csv_save(out / "sensitivity_all_settings.csv", rows)
    plot_sensitivity(rows, out)


def training_and_protocol_tables(data,scalar_cfg,panda_cfg,out):
    training=[];e2e=[]
    for p in (data/"scalar/models").glob("*/*/*/*_summary.json"):
        r=read(p)
        if "parameters" in r:training.append(dict(system=p.parents[2].name,mode=p.parents[1].name,seed=int(p.parent.name),component=p.stem,parameters=r["parameters"],epoch_seconds_mean=r["epoch_seconds_mean"]))
    for p in (data/"scalar/models").glob("*/*/*/E2E/e2e_summary.json"):
        r=read(p);entry=dict(system=p.parents[3].name,mode=p.parents[2].name,seed=int(p.parents[1].name))
        for label in ("initial","selected"):
            entry.update({label+"_"+k:v for k,v in r[label].items()})
        e2e.append(entry)
    csv_save(out/"parameters_and_training_times.csv",training);csv_save(out/"e2e_latent_and_physical_diagnostics.csv",e2e)
    spec=[r"\begin{table*}[t]",r"\centering",r"\caption{Locked physical and sampling specifications. Early domain exits are retained using valid masks.}",
          r"\label{tab:sim_specs}",r"\begin{tabular}{lrrrrrrr}",r"\toprule",r"System & $n$ & $m$ & $h$ & $\Delta t$ (s) & Train/Val/Test & $H$ & $\sigma_v$ \\",r"\midrule"]
    for system,cfg in [(s,scalar_cfg["systems"][s]) for s in ("duffing","pendulum")]+[("Panda",panda_cfg["systems"]["franka"])]:
        counts=cfg["trajectories"]
        horizon="--" if system=="duffing" else str(cfg.get("horizon",5))
        spec.append("%s & %d & %d & %d & %.3f & %d/%d/%d & %s & %.3f \\\\"%(system,cfg["n"],cfg["m"],cfg["lifted_dimension"],cfg["dt"],counts["train"],counts["validation"],counts["test"],horizon,cfg["train_sigma"]))
    (out/"sim_specs.tex").write_text("\n".join(spec+[r"\bottomrule",r"\end{tabular}",r"\end{table*}"])+"\n")
    lines=[r"\begin{table*}[t]",r"\centering",r"\caption{Locked training and numerical hyperparameters. Panda diagonal variable scaling preserves the selected physical QP; its slack penalty was selected on validation data.}",r"\label{tab:sim_hyperparams}",
           r"\begin{tabular}{lll}",r"\toprule",r"Parameter & Scalar systems & Panda \\",r"\midrule"]
    pairs=[("Stage I / II epochs",scalar_cfg["training"]["epochs"],panda_cfg["training"]["epochs"]),
           ("Encoder hidden widths",scalar_cfg["training"]["encoder_hidden"],panda_cfg["training"]["encoder_hidden"]),
           ("Gate interval",scalar_cfg["training"]["gate_bounds"],panda_cfg["training"]["gate_bounds"]),
           (r"$\lambda_{\rm L2}$",scalar_cfg["training"]["lambda_l2"],panda_cfg["training"]["lambda_l2"])]
    for label,key in [(r"$\epsilon_\ell$","risk_per_face"),(r"$\alpha_{\rm ewma}$","alpha_ewma"),(r"$(w_1,w_2)$",None),("OSQP absolute / relative tolerance","eps_abs"),("OSQP iteration limit","max_iter")]:
        left=scalar_cfg["controller"];right=panda_cfg["controller"]
        pairs.append((label,[left["slack_w1"],left["slack_w2"]] if key is None else left[key],
                      [right["slack_w1"],right["slack_w2"]] if key is None else right[key]))
    for label,left,right in pairs:lines.append("%s & %s & %s \\\\"%(label,str(left),str(right)))
    (out/"sim_hyperparams.tex").write_text("\n".join(lines+[r"\bottomrule",r"\end{tabular}",r"\end{table*}"])+"\n")
    (out/"protocol_complete.json").write_text(json.dumps(dict(scalar=scalar_cfg,panda=panda_cfg),indent=2)+"\n")


def main(root,data,out,representation):
    root,data,out=Path(root),Path(data),Path(out)
    scalar_cfg=yaml.safe_load((data/"scalar/config.yaml").read_text());panda_cfg=yaml.safe_load((data/"panda_config.yaml").read_text())
    dimension_panel(root,out);calibration_panel(representation,out);dare_panel(data,scalar_cfg,out)
    ellipse_panel(data,scalar_cfg,out);closed_loop_panels(data,scalar_cfg,panda_cfg,out)
    ood_panel(data,scalar_cfg,panda_cfg,out);sensitivity_panel(data,out)
    training_and_protocol_tables(data,scalar_cfg,panda_cfg,out)
