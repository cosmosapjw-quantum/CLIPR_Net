"""Reproduce the two panels from the public decision log and paired scores."""
import csv
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import t

folder = Path(sys.argv[1])
def read(name):
    with (folder / name).open() as f:
        return list(csv.DictReader(f))

table, diag = read("clock.csv"), read("diagnostics.csv")
fig,(left,right)=plt.subplots(1,2,figsize=(7.3,3.08),gridspec_kw={"width_ratios":[.98,1.25]})
labels=["Mixed", "Context switch", "Reversal"]
colors=["#095d78","#b34719","#14795a"]
for i,kind in enumerate(("mixed","mux","reverse")):
    rows=[r for r in table if r["kind"]==kind and r["ms"]=="280"]
    def obs(mode):
        return np.array([float(r["net"]) for r in sorted(rows,key=lambda r:r["seed"]) if r["mode"]==mode])
    for j,ref in enumerate(("Direct","Split","Structure","Cheap")):
        delta=100*(obs("Value")-obs(ref))
        left.errorbar(delta.mean(),3-j+.21*(1-i),xerr=t.ppf(.975,11)*delta.std(ddof=1)/np.sqrt(12),fmt="o",ms=3.5,capsize=2,lw=1,color=colors[i])
    sel=[r for r in diag if r["kind"]==kind and r["ms"]=="280" and r["validation_positive"]=="1"]
    v=[100*np.mean([float(r[col]) for r in sel]) for col in ["score","validation_target","proxy","full"]]
    right.plot(np.arange(4),v,marker="o",ms=4,label=f"{labels[i]} (n={len(sel)})",color=colors[i])
left.axvline(0,ls="--",color="#8195a7",lw=.9)
left.set_yticks([3,2,1,0],["Direct","Split","Structure","Cheap"])
left.set(xlim=(-3,3),ylim=(-.5,3.5),xlabel="Value minus reference (points)")
right.set_xticks(np.arange(4),["Logged\nestimate","Validation\ntarget","Next\nproxy","Next\nfull"])
right.axhline(0,ls="--",color="#8195a7",lw=.9)
right.set(ylabel="Expected gain or estimate (pp)",ylim=(-8,15))
right.legend(ncol=1,fontsize=6.7,frameon=False,loc="upper right",bbox_to_anchor=(1.03,1.03))
for ax,name in [(left,"A    Paired scores at 280 ms"),(right,"B    Selected decisions only")]:
    ax.tick_params(labelsize=8)
    ax.xaxis.label.set_size(8)
    ax.yaxis.label.set_size(8)
    ax.set_title(name,fontsize=10,fontweight="bold",loc="left",pad=10)
    ax.spines[["top","right"]].set_visible(False)
    ax.spines[["left","bottom"]].set_color("#a9b6bd")
    ax.set_axisbelow(True)
    ax.grid(axis="y",color="#e0e5e8",lw=.65)
fig.tight_layout(w_pad=1.3)
fig.savefig(sys.argv[2],bbox_inches="tight",metadata={"CreationDate":None})
