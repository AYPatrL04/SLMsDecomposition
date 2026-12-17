"""Vector figures for the paired E10 readout."""
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D

INK, GREEN, ORANGE = "#193348", "#00776a", "#b65422"


def figures(out, points, effects, shared, cross):
    plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK, "xtick.color": INK,
                         "svg.fonttype": "path", "svg.hashsalt": "e10", "font.size": 10})

    def chart(title, subtitle, legend, footer, rows, stem, paired):
        fig, ax = plt.subplots(figsize=(11.3, 2.8 + len(rows)*.76))
        fig.subplots_adjust(left=.27, right=.78, top=1-1.32/fig.get_figheight(), bottom=.93/fig.get_figheight())
        fig.text(.035, .93, title, weight="bold", size=15)
        fig.text(.035, .93-.31/fig.get_figheight(), subtitle, size=10)
        handles = [Line2D([], [], ls="", marker=m, color=c, ms=7) for m,c in (("o",GREEN), ("D",ORANGE))]
        fig.legend(handles, legend, frameon=False, ncol=2, loc="upper right", bbox_to_anchor=(.977,.872))
        ax.set_ylim(len(rows)-.48, -.52)
        lo, hi = (-38,38) if paired else (0,100)
        lower = min(v[1] for _, p in rows for v in p)
        upper = max(v[2] for _, p in rows for v in p)
        ax.set_xlim(min(lo,lower-3),max(hi,upper+3))
        ax.set_yticks([])
        ax.grid(axis="x", color="#dce6ea", lw=.8)
        ax.set_axisbelow(True)
        for s in ax.spines.values():
            s.set_visible(False)
        if paired:
            ax.axvline(0,ls="--",lw=1.1,c="#8199a6")
        ax.tick_params(length=0,pad=6)
        for i,(label, pair) in enumerate(rows):
            ax.text(-.035,i,label,transform=ax.get_yaxis_transform(),ha="right",va="center",weight="bold")
            if i:
                ax.axhline(i-.5,c="#dce6ea",lw=.8)
            if not paired:
                ax.plot([v[0] for v in pair],[i-.16,i+.16],color="#9fb0b9",lw=1.6)
            for (v,x,y),dy,color,m in zip(pair,[-.16,.16],[GREEN,ORANGE],["o","D"]):
                if paired:
                    ax.plot([x,y],[i+dy]*2,marker="|",c=color,ms=8,lw=1.8)
                ax.plot(v,i+dy,marker=m,ms=7,color=color,mec="white",mew=.8)
                text = f"{v:+.2f}  [{x:+.2f}, {y:+.2f}]" if paired else f"{v:.2f}%"
                ax.text(1.025,i+dy,text,transform=ax.get_yaxis_transform(),va="center",color=color)
        fig.text(.035,.15/fig.get_figheight(),footer,size=8.8,linespacing=1.5)
        fig.savefig(out / (stem+".svg"),metadata={"Date":None})
        plt.close(fig)

    chart("Solving, locating an error and recovering the answer",
          "Sentence minus whole, percentage points with paired 95% intervals", ["MathGAP","CLUTRR"],
          f"Accuracy uses all questions. The other contrasts use {shared[0]} MathGAP and {shared[1]} CLUTRR shared failures across two seeds.\n"
          "The hit comparison is exploratory. Recovery requires a supplied reference translation of the selected line.",
          list(zip(["Correct final answer","Selected line is wrong","Correct edit restores answer"],zip(*effects))),
          "findings",True)
    chart("Accuracy by panel and training seed","Qwen3.5-0.8B with the same deterministic executor",
          ["Sentence","Whole passage"],
          "Each row gives one seed on one task. Refusals count as errors. Development cases are excluded from the E10 estimates.\n"
          "The two systems use different training mixtures and output lengths.",
          [(name,[(a,a,a),(b,b,b)]) for name,a,b in points],"comparison",False)

    fig, (risk, hit) = plt.subplots(1, 2, figsize=(11.3, 4.9), gridspec_kw={"width_ratios":[1.25, 1]})
    fig.subplots_adjust(left=.084, right=.96, bottom=.24, top=.71, wspace=.4)
    fig.text(.035, .92, "Risk and error localization on the same MathGAP answers", weight="bold", size=15)
    fig.text(.035, .85, "Seed 3 as producer   /   Seed 2 as peer   /   Each ranking keeps its own highest-scoring answers")
    risk.axvline(50, color="#8594a1", ls="--", lw=1)
    for (z, color, name, shift) in zip(cross, [ORANGE,GREEN], ["Producer", "Producer + peer"], [-.18,.18]):
        n = len(z["curve"])
        risk.plot([100*i/n for i in range(1,n+1)], 100*z["curve"], color=color, lw=2, label=name)
        risk.plot(50, 100*z["curve"][n//2-1], "o", color=color)
        for j, denom in enumerate((z["eligible"], n-z["correct"])):
            if denom:
                height = 100*z["hits"]/denom
                hit.bar(j+shift, height, width=.32, color=color)
                hit.text(j+shift,height+2,f"{height:.1f}%",ha="center",color=color,weight="bold",size=9)
    risk.set(xlim=(0,100), xlabel="Answers retained (%)", ylabel="Error rate (%)")
    risk.set_ylim(bottom=0)
    risk.legend(frameon=False, loc="upper left")
    hit.set(ylim=(0,115), ylabel="Pointer hit rate (%)")
    hit.set_xticks([0,1], ["Eligible failures","All failures"])
    for axis in [risk,hit]:
        axis.spines[["top","right"]].set_visible(False)
        axis.grid(axis="y",color="#dce6ea")
        axis.set_axisbelow(True)
    fig.text(.035,.06,"The dashed line marks 50% coverage. Rescoring changes the ranking and the nominated unit. The generated answers are fixed.",size=9)
    fig.savefig(out/"ranking.svg", metadata={"Date":None})
    plt.close(fig)
