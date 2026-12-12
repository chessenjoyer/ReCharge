"""Rebuild both manuscript figures from the ablation CSV and the public study checkout."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mt
import scienceplots

OUT = Path("runs/paper")
OUT.mkdir(parents=True, exist_ok=True)
EXP=Path(sys.argv[1])/"experiments"
plt.style.use(["science","no-latex"])
mpl.rcParams.update({"font.family":"DejaVu Sans","font.size":11.8,"axes.titlesize":12.5,
    "xtick.labelsize":10.2,"ytick.labelsize":11.1,"axes.linewidth":.75,"lines.linewidth":1.3,
    "text.color":"#19232c","axes.labelcolor":"#19232c","xtick.color":"#19232c",
    "ytick.color":"#19232c","xtick.top":False,"ytick.right":False,"pdf.fonttype":42})
blue="#195d88"
orange="#ad4915"
ink="#172635"
def axes(ax):
    ax.spines[['left','right','top']].set_visible(False)
    ax.tick_params(axis="both",which="both",direction="out")
    ax.tick_params(axis='y',length=0,pad=6)
    ax.minorticks_off()
    ax.grid(axis="x",color="#dce3e7",linewidth=.65)
    ax.set_axisbelow(True)

data=pd.read_csv(Path(__file__).with_name("ablation.csv"))
fig, parts=plt.subplots(1,2,figsize=(8.55,3.8),sharey=True)
fig.subplots_adjust(left=.17,right=.975,bottom=.115,top=.886,wspace=.115)
order=["XJTU-2C","XJTU-3C","XJTU-R2.5","XJTU-R3","XJTU-RW","XJTU-satellite","macro"]
for ax,metric,title in zip(parts,["rmse_pp","mape_pct"],["Change in RMSE (pp)","Change in MAPE (pp)"]):
    axes(ax)
    z=data.loc[data.metric==metric].set_index("scope").loc[order]
    ax.set_title(title,pad=9)
    ax.axvline(0,color=ink,lw=1)
    ax.axhline(2.5,color="#9aa9b1",lw=.7,ls="--")
    ax.axhline(5.5,color="#9aa9b1",lw=.7)
    for i,(_,r) in enumerate(z.iterrows()):
        x=r.expanded_minus_trees
        color=blue if i<3 else orange if i<6 else ink
        ax.plot([r.lo,r.hi],[i,i],color=color,lw=1.65)
        ax.plot([r.lo,r.hi],[i,i],"|",color=color,ms=6,mew=1.15)
        ax.plot(x,i,marker="osD"[min(i//3,2)],color=color,ms=6.5,mec="white",mew=.7)
    ax.set_yticks(range(7),["2C","3C","R2.5","R3","RW","Satellite","All modes"])
    ax.set_ylim(6.53,-.53)
    ax.set_xlim(-.09 if metric=="rmse_pp" else -.067,.024)
    ax.xaxis.set_major_locator(mt.MultipleLocator(.02))
    ax.xaxis.set_major_formatter(mt.StrMethodFormatter("{x:.2f}"))
fig.savefig(OUT/"xjtu.pdf",metadata={"Creator":"Matplotlib","CreationDate":None})
plt.close(fig)

gap=pd.read_csv(EXP/"cs2_benchmark/results/gaps.csv").groupby("held").median(numeric_only=True)
fig,ax=plt.subplots(figsize=(8.55,2.77))
fig.subplots_adjust(left=.145,right=.923,bottom=.25,top=.8)
axes(ax)
a=gap.mae_other_pp.values
b=gap.mae_gap_pp.values
pos=np.arange(4)
ax.hlines(pos,a,b,lw=1.4,color="#abb8be")
ax.scatter(a,pos,color=blue,marker="o",s=55,label="Other scored rows",zorder=3)
ax.scatter(b,pos,color=orange,marker="s",s=49,label="First scored row after a gap",zorder=3)
for i,(first,last) in enumerate(zip(a,b)):
    ax.text(first-.17,i,f"{first:.2f}",color=blue,ha="right",va="center",fontsize=10.4)
    ax.text(last+.17,i,f"{last:.2f}",color=orange,ha="left",va="center",fontsize=10.4)
ax.legend(loc="lower center",bbox_to_anchor=(.50,1.005),frameon=False,ncol=2,handletextpad=.22)
ax.set_yticks(pos,[k.replace("_","-") for k in gap.index])
ax.set_ylim(3.47,-.47)
ax.set_xlim(-.45,max(b)+.7)
ax.set_xlabel("Mean absolute error (pp)",labelpad=5)
fig.savefig(OUT/"gaps.pdf",metadata={"Creator":"Matplotlib","CreationDate":None})
print(gap.to_string())
