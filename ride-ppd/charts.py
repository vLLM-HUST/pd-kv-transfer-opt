"""Render data-only figures from reproduced CSVs. Optional matplotlib dependency."""
import argparse
import csv
from pathlib import Path
from statistics import median

import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager as fm
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

BASE=Path(__file__).resolve().parents[1]/"results/2026-12-28-ride-ppd"
COLORS=["#748394","#315C94","#00826B","#AC5D19"]
LABELS=["只有解码","冷算 1024","命中 2048，追加 1024","冷算 3072"]
INK="#162F42"


def configure(font=None):
    if font:
        fm.fontManager.addfont(font)
        family=fm.FontProperties(fname=font).get_name()
    else:
        families={x.name for x in fm.fontManager.ttflist}
        family=next((f for f in ("Microsoft YaHei","Noto Sans CJK SC","Source Han Sans SC","PingFang SC")
                     if f in families),None)
        if not family:
            raise SystemExit("Pass --font with a Chinese .ttf, .ttc or .otf")
    plt.rcParams.update({"font.family":family,"font.size":11,"text.color":INK,
                         "axes.edgecolor":"#BBCBD6","axes.titleweight":"bold",
                         "axes.spines.top":False,"axes.spines.right":False,
                         "axes.spines.left":False,"axes.unicode_minus":False,
                         "axes.labelcolor":INK,"axes.titlecolor":INK,
                         "xtick.color":INK,"ytick.color":INK,
                         "xtick.major.size":0,"ytick.major.size":0,
                         "axes.axisbelow":True,"figure.facecolor":"white"})


def read(d,name):
    with (d/(name+".csv")).open(encoding="utf-8",newline="") as f:
        return list(csv.DictReader(f))


def save(fig,path):
    fig.savefig(path,dpi=180,facecolor="white",bbox_inches="tight",pad_inches=.18)
    plt.close(fig)


def interference(a):
    rows=read(a.data,"interference_trials")
    fig,axs=plt.subplots(1,2,figsize=(12,5.4))
    fig.subplots_adjust(left=.055,right=.984,top=.72,bottom=.22,wspace=.16)
    fig.text(.012,.947,"一次预填充对已有解码请求的影响",fontsize=18,weight="bold")
    xvals=[20,100,200]
    for ax,field,title in zip(axs,("tpot_pct","worst"),("平均 TPOT 相对无干扰组的变化（%）",
                                                      "每条请求的最大输出间隔，按请求平均（ms）")):
        ax.set_title(title,loc="left",pad=15,fontsize=12)
        ax.grid(axis="y",color="#E0E8ED",linewidth=.8)
        ax.set_xticks(range(3),labels=[str(n) for n in xvals])
        ax.set_xlabel("同批解码请求数",labelpad=8)
        ax.set_xlim(-.49,2.49)
        if field=="tpot_pct":
            ax.axhline(0,linewidth=.9,color="#809CAA")
        else:
            ax.set_ylim(0,535)
        for i,n in enumerate(xvals):
            for j,kind in enumerate(("base","full","append","equal_total")):
                if field=="tpot_pct" and not j:
                    continue
                subset=[float(r[field]) for r in rows if r["arrival"]=="overlap"
                        and int(r["n"])==n and r["kind"]==kind]
                assert len(subset)==5
                x=i+(.20*(j-1.5) if field=="worst" else .22*(j-2))
                xx=[x+.023*(t-2) for t in range(5)]
                ax.scatter(xx,subset,color=COLORS[j],s=28,alpha=.53,linewidths=0,zorder=3)
                ax.plot([x-.071,x+.071],[median(subset)]*2,color=COLORS[j],lw=2.8,zorder=4)
    handles=[Line2D([0],[0],color=c,marker="o",markersize=6,lw=2.5,label=l) for c,l in zip(COLORS,LABELS)]
    fig.legend(handles=handles,loc="upper left",bbox_to_anchor=(.001,.92),frameon=False,
               ncol=4,columnspacing=1.9,handlelength=1.5)
    fig.text(.014,.021,"每点代表一次试验，横线为五次中位数。每条背景请求生成 64 个 token。左图逐轮配对，右图展示绝对间隔。",fontsize=10,color="#415E71")
    save(fig,a.dest/"interference.png")


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--data",type=Path,default=BASE/"tables")
    p.add_argument("--dest",type=Path,default=BASE/"figures")
    p.add_argument("--font")
    a=p.parse_args()
    a.dest.mkdir(exist_ok=True,parents=True)
    configure(a.font)
    interference(a)


if __name__=="__main__":
    main()
