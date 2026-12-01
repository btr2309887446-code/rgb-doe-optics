"""Render the optical layout and the measured training and calibration evidence."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
from bench import HERE,OUT,load_json

COLORS=["#11676e","#a44212","#57529a"]


def layout():
    fig,ax=plt.subplots(figsize=(12,4.7),layout="constrained")
    ax.set(xlim=(0,13),ylim=(0,5))
    ax.axis("off")
    def box(x,y,w,label,c):
        ax.add_patch(FancyBboxPatch((x,y),w,.64,boxstyle="round,pad=0.07",
                     fc=c,ec="none"))
        ax.text(x+w/2,y+.32,label,ha="center",va="center",fontsize=10,color="white")
    def arrow(x1,x2,y,c):
        ax.annotate("",(x2,y),(x1,y),arrowprops=dict(arrowstyle="->",color=c,lw=1.7))
    ax.text(.1,4.68,"Measurements along the optical path",weight="bold",fontsize=17,color="#183438")
    labels=[("Input",.12,1.0),("DOE 1",1.65,1.05),("SA 1",3.8,.94),("DOE 2",5.18,1.05),
            ("SA 2",7.28,.94),("DOE 3",8.75,1.05),("20 ROIs",11.14,1.37)]
    for j,(label,x,w) in enumerate(labels):
        box(x,3.38,w,label,"#11676e" if "DOE" in label else "#416775")
        if j+1<len(labels):
            arrow(x+w,labels[j+1][1],3.7,"#18484d")
    for x in [2.8,3.6,6.35,7.08,9.94,10.92]:
        ax.plot([x,x],[3.76,4.06],color="#a44212",lw=1.3)
        ax.scatter([x],[4.08],s=27,color="#a44212")
    for xa,xb,j in [(2.79,3.7,1),(6.32,7.18,2),(9.9,11.02,3)]:
        arrow(xb,xa,2.82,"#a44212")
        ax.text((xa+xb)/2,2.52,f"segment {j}",ha="center",fontsize=9)
    ax.text(.1,2.04,"Forward",weight="bold",color="#11676e")
    ax.text(1.62,2.04,"6 field planes × 4 reference phases + 1 ordinary ROI image = 25 frames")
    ax.text(.1,1.50,"Reverse",weight="bold",color="#a44212")
    ax.text(1.62,1.50,"3 reciprocal sections × 4 reference phases = 12 frames; regenerate the error at each film")
    ax.text(.1,.96,"Camera",weight="bold",color="#416775")
    ax.text(1.62,.96,"Switch the relay between planes; combine the wave with a phase-stepped reference (50:50)")
    ax.text(.1,.42,"Controller",weight="bold",color="#416775")
    ax.text(1.62,.42,"Recover complex fields → local phase derivatives → project onto cosine modes → Adam → 3 DOEs")
    fig.savefig(HERE/"optical_path.png",dpi=160)
    plt.close(fig)


def results():
    lr=load_json(OUT/"pilot.json")["lr"]
    fig,axes=plt.subplots(1,2,figsize=(10,4.2),layout="constrained",sharey=True)
    for ax,mode in zip(axes,["paired","shuffled"]):
        for seed,color in enumerate(COLORS):
            base=load_json(OUT/f"{mode}_{seed}_{lr:g}"/"history.json")
            fine=load_json(OUT/f"fine_{mode}_{seed}_{lr:g}"/"history.json")
            a=[r for r in base["history"] if r["tag"]=="scheduled"]
            ax.plot([r["frames"]/1e6 for r in a],[100*r["accuracy"] for r in a],
                    lw=1.4,color=color,label=f"seed {seed}")
            offset=base["training_ledger"]["frames"]
            ax.plot([(offset+r["frames"])/1e6 for r in fine["history"]],
                    [100*r["accuracy"] for r in fine["history"]],"o--",lw=1.1,ms=3,color=color)
        ax.axhline(90,lw=.8,color="grey")
        ax.set(title={"paired":"Correctly paired fields","shuffled":"Batch-shifted reverse fields"}[mode],
               xlabel="Training camera frames (millions)",ylim=(5,100))
        ax.legend(loc="lower right")
    axes[0].set_ylabel("Single-shot validation accuracy (%)")
    fig.savefig(HERE/"accuracy_vs_frames.png",dpi=160)
    plt.close(fig)
    rows=load_json(OUT/"calibration.json")["checks"]
    fig,axes=plt.subplots(1,3,figsize=(11.4,3.8),layout="constrained")
    for ax,r in zip(axes,[r for r in rows if r["noise"] and not r["wrong_pair"]][-3:]):
        a,b=np.array(r["finite_difference"]),np.array(r["predicted"])
        v=max(np.abs(a).max(),np.abs(b).max())*1.04
        ax.plot([-v,v],[-v,v],lw=1,color="#9aabb2")
        ax.scatter(a,b,color=COLORS[0],s=18)
        ax.set(aspect="equal",xlim=(-v,v),ylim=(-v,v),
               xlabel="Measured loss difference / (2h)",
               title=f"{r['layers']} DOE · {'absorbers' if r['sa'] else 'linear'}\ncosine {r['cosine']:.3f}")
    axes[0].set_ylabel("Interferometric directional derivative")
    fig.savefig(HERE/"gradient_vs_difference.png",dpi=160)
    plt.close(fig)


if __name__=="__main__":
    layout()
    results()

