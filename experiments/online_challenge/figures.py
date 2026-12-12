"""Figures for the matched online comparison and the independent external tests."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scienceplots  # noqa: F401

HERE = Path(__file__).resolve().parent
BLUE = "#184A80"
GREEN = "#00796C"
RED = "#AF4727"
plt.style.use(["science","no-latex"])
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10.2,
                     "axes.spines.right":False,"axes.spines.top":False,
                     "xtick.top":False,"ytick.right":False,"xtick.minor.visible":False,
                     "ytick.minor.visible":False,"xtick.direction":"out","ytick.direction":"out",
                     "axes.edgecolor":"#6c7d90","axes.linewidth":.8,"text.color":"#122334",
                     "axes.grid":True,"grid.alpha":.25})


def pairs():
    by_group = pd.read_csv(HERE/"results/by_group.csv", index_col=0).drop(index="macro")
    fig,ax = plt.subplots(figsize=(8,3.55))
    y=np.arange(len(by_group))
    a,b = by_group.liu_rmse_pp,by_group.recharge_pairs_rmse_pp
    ax.hlines(y,a,b,color="#9ba9b9",lw=1.8,zorder=1)
    ax.scatter(a,y,label="PIKAN_opt",color=BLUE,s=45,zorder=3)
    ax.scatter(b,y,label="ReCharge на тех же парах",color=GREEN,s=46,marker="D",zorder=4)
    for yy, one, two in zip(y,a,b):
        gain = (two/one-1)*100
        label = f"{gain:+.1f}%".replace(".",",").replace("-","−")
        ax.text(.455,yy,label,color=GREEN if gain<0 else RED,va="center",weight="bold")
    ax.set_yticks(y,by_group.index.str.replace("XJTU-", ""))
    ax.set_ylim(len(y)-.55,-.55)
    ax.set_xlim(0,.52)
    ax.set_xticks(np.arange(5)/10,["0","0,1","0,2","0,3","0,4"])
    ax.set_xlabel("RMSE в процентных пунктах SoH")
    ax.grid(axis="y",visible=False)
    ax.legend(loc="lower left",bbox_to_anchor=(0,1.02),ncols=2,frameon=False,borderaxespad=0)
    fig.savefig(HERE/"results/paired_xjtu.png",dpi=215,bbox_inches="tight",pad_inches=.05)
    plt.close(fig)


def transfer():
    frame = pd.read_csv(HERE.parent/"charge_transfer/results/summary.csv",index_col=0)
    names = {"kit":"KIT v2","nasa":"NASA PCoE","calce":"CALCE CS2","patrizi":"Patrizi 4C",
             "OCVdc_now":"Oxford, 40 мА","C1dc_100":"Oxford, 1C +100"}
    change = ((frame.ensemble_rmse_pp/frame.boosting_rmse_pp-1)*100).sort_values()
    fig,ax=plt.subplots(figsize=(8,3.35))
    y=np.arange(len(change))
    ax.barh(y,change,height=.52,color=[GREEN if v<0 else RED for v in change])
    ax.axvline(0,color="#112c49",lw=.9)
    for k,value in enumerate(change):
        ax.text(value+(1 if value>=0 else -1),k,f"{value:+.1f}%".replace(".",",").replace("-","−"),
                va="center",ha="left" if value>=0 else "right",color=GREEN if value<0 else RED,weight="bold")
    ax.set_yticks(y,[names[x] for x in change.index])
    ax.set_xlim(-34,31)
    ax.invert_yaxis()
    ax.set_xlabel("Изменение RMSE ансамбля относительно CatBoost, %")
    ax.grid(axis="y",visible=False)
    fig.savefig(HERE/"results/transfer.png",dpi=210,bbox_inches="tight",pad_inches=.05)
    plt.close(fig)


if __name__ == "__main__":
    pairs()
    transfer()
