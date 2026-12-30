"""Reproducible safety/accuracy trade-offs and boundary trajectories."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np

from run_cc_kmpc import FRANKA_SEEDS, Job
from run_closed_loop import PENDULUM_SEEDS
from scenarios import CONST, DET, JAC, KAPPA, LQT, SF, SHIFT

STYLES = {
    LQT:("#646464","--","x","Unconstrained LQT"),
    DET:("#222222",":","s","Deterministic MPC"),
    SF:("#0072B2","--","^","1-step safety filter"),
    CONST:("#009E73",(0,(5,2)),"D","CC-MPC (Const-Cov)"),
    JAC:("#D55E00","-","o","CC-MPC (JacBlock)"),
    SHIFT:("#8064A2",(0,(1,1.5)),"v","CC-MPC (JacBlock + Shift)"),
}


def save(fig, output, name):
    root = output/"plots"
    fig.savefig(root/f"{name}.pdf",bbox_inches="tight")
    fig.savefig(root/f"{name}.png",dpi=300,bbox_inches="tight")
    plt.close(fig)


def legend(fig, methods, extra=None):
    handles = [Line2D([0],[0],color=STYLES[m][0],linestyle=STYLES[m][1],marker=STYLES[m][2],
                      markersize=4,label=STYLES[m][3]) for m in methods]
    if extra:
        handles.extend(extra)
    fig.legend(handles=handles,loc="outside lower center",ncols=len(handles),fontsize=7.5)


def pareto_plot(output, summary, settings, name, pendulum):
    fig,axes = plt.subplots(2,2,figsize=(8.1,5.75),layout="constrained")
    for row,(scenario,mode) in enumerate(settings):
        for col,sigma in enumerate((.002,.005)):
            ax = axes[row,col]
            ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
            points = [r for r in summary["pareto"] if (r["scenario"],r["mode"],r["sigma"])==(scenario,mode,sigma)]
            scale = 1. if pendulum else 1000.
            reference = next(r for r in points if r["variant"]==DET)
            for method in (CONST,JAC,SHIFT):
                path = [r for r in points if r["variant"]==method]
                if not path:
                    continue
                path = [reference,*sorted(path,key=lambda r:r["kappa"])]
                c,style,marker,_ = STYLES[method]
                ax.plot([r["rmse"]*scale for r in path],[r["violation_pct"] for r in path],c=c,
                        linestyle=style,marker=marker,markersize=3)
            nd = sorted((r for r in points if r["nondominated"]), key=lambda r:r["rmse"])
            ax.scatter([r["rmse"]*scale for r in nd],[r["violation_pct"] for r in nd],s=48,
                       facecolors="none",edgecolors="#323232",linewidths=.65,zorder=7)
            ax.scatter([reference["rmse"]*scale],[reference["violation_pct"]],color="#222222",marker="s",s=20,zorder=8)
            ax.axhline(5,color="#7f7f7f",linewidth=.85,linestyle="-.")
            title = mode if pendulum else scenario.replace("eight","Eight")
            ax.set_title(f"{title}  |  " + r"$\sigma_v=$" + f"{sigma:g}")
            if col == 0:
                ax.set_ylabel("Step violation (%)" if pendulum else "Boundary-step violation (%)")
            if row == 1:
                ax.set_xlabel("Angle RMSE (rad)" if pendulum else "End-effector RMSE (mm)")
    fig.suptitle("Inverted pendulum | safety and tracking trade-off" if pendulum else
                 "Franka Eight, control-lifted | safety and tracking trade-off")
    legend(fig,(DET,CONST,JAC,SHIFT),
           [Line2D([0],[0],marker="o",markerfacecolor="none",markeredgecolor="#333333",
                   linestyle="none",label="Nondominated")])
    save(fig,output,name)


def sample(output, scenario, mode, sigma, method):
    pendulum = scenario in ("1A","1B")
    start = PENDULUM_SEEDS[0] if pendulum else FRANKA_SEEDS[0]
    size = 10 if pendulum else 2
    job = Job(scenario,mode,sigma,method,0. if method in (LQT,DET) else KAPPA,tuple(range(start,start+size)))
    with np.load(output/"shards"/(job.path_id+".npz")) as f:
        return {k:f[k] for k in f.files}


def pendulum_paths(output):
    methods = (LQT,DET,SF,CONST,JAC,SHIFT)
    fig,axes = plt.subplots(2,2,figsize=(8.4,5.2),layout="constrained")
    for row,mode in enumerate(("bilinear","control-lifted")):
        for col,scenario in enumerate(("1A","1B")):
            ax = axes[row,col]
            for method in methods:
                data = sample(output,scenario,mode,.005,method)
                tm = .02*np.arange(len(data["states"]))
                color,style,_,_ = STYLES[method]
                ax.plot(tm,data["states"][:,0]*np.pi,color=color,linestyle=style,linewidth=1.03)
            ax.axhline(.3,color="#272727",linewidth=.8)
            if scenario=="1A":
                ax.plot(tm,data["references"][:,0]*np.pi,color="#999999",linestyle=":",linewidth=1.0)
                ax.axhline(-.3,color="#272727",linewidth=.8)
            else:
                ax.set_xlim(0.,.62)
            ax.set_title(f"{scenario}  |  {mode}")
            if col == 0:
                ax.set_ylabel("Angle (rad)")
            if row == 1:
                ax.set_xlabel("Time (s)")
    fig.suptitle(r"Inverted pendulum  |  $\sigma_v=0.005$, paired seed 10001")
    legend(fig,methods)
    save(fig,output,"pendulum_trajectories")


def franka_paths(output):
    methods = (DET,SF,CONST,JAC,SHIFT)
    fig,axes = plt.subplots(4,2,figsize=(10.3,8.5),layout="constrained")
    for row,scenario in enumerate(("eight-2A","eight-2B","star-2A","star-2B")):
        title = scenario[0].upper()+scenario[1:]
        for method in methods:
            data = sample(output,scenario,"control-lifted",.005,method)
            tm = .02*np.arange(1,len(data["states"]))
            color,style,_,_ = STYLES[method]
            depth = data["depths"].max(axis=1)
            scale = 1. if scenario.endswith("2A") else 1000.
            axes[row,0].plot(tm,depth*scale,color=color,linestyle=style,linewidth=.9)
            axes[row,1].plot(tm,1000*data["errors"],color=color,linestyle=style,linewidth=.9)
        ax = axes[row,0]
        ax.axhline(0.,color="#242424",linewidth=.85)
        ax.fill_between(tm,0,1,where=data["boundary"],transform=ax.get_xaxis_transform(),color="#A3AAAB",alpha=.15)
        ax.set_ylabel(f"{title}\n" + ("Depth (rad)" if scenario.endswith("2A") else "Depth (mm)"))
        axes[row,1].set_ylabel("EE error (mm)")
        if row == 0:
            ax.set_title("Signed maximum depth across walls")
            axes[row,1].set_title("End-effector tracking error")
    for ax in axes[-1]:
        ax.set_xlabel("Time (s)")
    fig.suptitle(r"Franka, control-lifted  |  $\sigma_v=0.005$, paired seed 26112621")
    legend(fig,methods)
    save(fig,output,"franka_wall_trajectories")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    args = parser.parse_args()
    plt.rcParams.update({
        "font.family":"serif","font.serif":["DejaVu Serif"],"font.size":8.7,"axes.titlesize":9.,
        "axes.spines.top":False,"axes.spines.right":False,"axes.grid":True,"grid.alpha":.15,
        "legend.frameon":False,"pdf.fonttype":42,"ps.fonttype":42,
    })
    root = args.output
    (root/"plots").mkdir(exist_ok=True)
    summary = json.loads((root/"summary.json").read_text())
    pareto_plot(root,summary,(("1A","bilinear"),("1A","control-lifted")),"pendulum_pareto",True)
    pareto_plot(root,summary,(("eight-2A","control-lifted"),("eight-2B","control-lifted")),"franka_pareto",False)
    pendulum_paths(root)
    franka_paths(root)


if __name__ == "__main__":
    main()

