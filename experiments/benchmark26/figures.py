"""Generate the comparison figures from the saved tables."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scienceplots

ROOT = Path(__file__).parent / "results"
plt.style.use(["science","no-latex"])
plt.rcParams.update({"font.family":"DejaVu Sans", "font.size":10, "axes.spines.top":False,
                     "axes.spines.right":False, "axes.spines.left":False,
                     "xtick.top":False, "ytick.right":False, "xtick.minor.visible":False,
                     "ytick.minor.visible":False, "axes.edgecolor":"#718191",
                     "text.color":"#122334", "xtick.direction":"out","ytick.left":False})
BLUE, TEAL, ORANGE = "#204C7A", "#007968", "#B04622"


def by_group():
    df = pd.read_csv(ROOT/"by_group.csv", index_col="group").drop("macro")
    y = np.arange(len(df))
    fig,ax = plt.subplots(figsize=(8,3.8))
    a,b = df.recharge_rmse_pp,df.expanded_rmse_pp
    ax.set_axisbelow(True)
    ax.grid(axis="x",alpha=.22)
    ax.hlines(y,a,b,lw=2,color="#9CABBA")
    ax.scatter(a,y,label="Исходный ансамбль",color=BLUE,s=45,zorder=3)
    ax.scatter(b,y,label="Расширенный подбор",marker="D",color=TEAL,s=39,zorder=4)
    for i, d in enumerate(100*(b/a-1)):
        ax.text(.316,i,f"{d:+.1f}%".replace(".",","),ha="right",va="center",
                color=TEAL if d<0 else ORANGE,weight="bold")
    ax.set_yticks(y,df.index.str.replace("XJTU-",""))
    ax.set_ylim(len(y)-.55,-.55)
    ax.set_xlim(.06,.32)
    ax.set_xticks([.1,.15,.2,.25,.3],["0,10","0,15","0,20","0,25","0,30"])
    ax.set_xlabel("RMSE в процентных пунктах SoH")
    ax.legend(loc="lower left",bbox_to_anchor=(0,1.01),ncol=2,frameon=False)
    fig.savefig(ROOT/"regimes.png",dpi=200,bbox_inches="tight")
    plt.close(fig)


def differences():
    df = pd.read_csv(ROOT/"paired.csv").query('metric == "rmse_pp"').set_index(["model","reference"])
    items = [("expanded","recharge","Новый состав и исходный"),
             ("expanded","liang","Новый состав и CCT-Net"),
             ("recharge","liang","Исходный и CCT-Net"),
             ("sc_pinn","gru","SC-PINN и GRU"),
             ("recharge_pairs","pgkan","На парах и PGKAN"),
             ("recharge_pairs","liu","На парах и PIKAN")]
    fig,ax = plt.subplots(figsize=(8,3.15))
    ax.axvline(0,color="#697689",ls="--",lw=1)
    for i,(model,ref,_) in enumerate(items):
        r = df.loc[(model,ref)]
        color = TEAL if r.upper<0 else BLUE
        ax.hlines(i,r.lower,r.upper,color=color,lw=2)
        ax.scatter(r.delta,i,s=38,color=color)
    ax.set_ylim(len(items)-.55,-.55)
    ax.set_yticks(range(len(items)),[label for _,_,label in items])
    ax.set_xticks([-.12,-.09,-.06,-.03,0],["−0,12","−0,09","−0,06","−0,03","0"])
    ax.set_xlabel("Разность RMSE первого и второго методов, п.п.")
    ax.set_axisbelow(True)
    ax.grid(axis="x",alpha=.2)
    fig.savefig(ROOT/"differences.png",dpi=200,bbox_inches="tight")
    plt.close(fig)


if __name__=="__main__":
    by_group()
    differences()
