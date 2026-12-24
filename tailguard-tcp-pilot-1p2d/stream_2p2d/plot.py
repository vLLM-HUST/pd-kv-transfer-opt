"""Regenerate the throughput and handoff figure from the verified events."""
import gzip
import json
from pathlib import Path
import sys
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np


def load(p):
    return {r["arm"]: r for r in json.loads(p.read_text())}


def rolling(path, arm):
    with gzip.open(path / "client.jsonl.gz", "rt") as f:
        c = list(map(json.loads, f))
    z, = [r["window_start"] for r in c if r.get("arm")==arm and "window_start" in r]
    calls = [r for r in c if r.get("id", "").startswith(arm+"-") and r["start"] >= z]
    tokens = np.array(sorted(t-z for r in calls for t in r["tokens"]), dtype=np.int64)
    assert len(calls) == 200 and len(tokens) == 12291
    ns = 10**9
    end = max(r["end"] for r in calls) - z
    x = np.r_[np.arange(10*ns,end,ns), end]
    return x/ns, (np.searchsorted(tokens,x)-np.searchsorted(tokens,x-10*ns))/10


def plot(root):
    old = load(root/"baseline/summary.json")
    new = load(root/"study/summary.json")
    font = "Microsoft YaHei" if Path("C:/Windows/Fonts/msyh.ttc").exists() else "Noto Sans CJK SC"
    plt.rcParams.update({"font.family": [font,"DejaVu Sans"],"font.size":11,
                         "axes.unicode_minus":False, "pdf.fonttype":42})
    fig = plt.figure(figsize=(14,8))
    ink,muted,gray = "#142e43","#51687a","#d7e2ea"
    blue,orange = "#0067a5","#bd4a11"
    def label(x,y,s,sz=12,strong=False,c=ink):
        fig.text(x,y,s,va="center",color=c,fontsize=sz,weight="bold" if strong else "normal")
    label(.066,.94,"同一批 200 条请求，修复交接开销后带宽影响有多大？",21,True)
    label(.066,.878,"2P2D   /   8 张 910B2   /   每组输出 12,291 token   /   固定历史输出，保留工具等待",12,c=muted)
    for x,col,s in [(.661,blue,"不限速"),(.807,orange,"共享 1 Gbps")]:
        fig.add_artist(plt.Line2D([x,x+.027],[.878,.878],color=col,lw=3))
        label(x+.035,.878,s,12,True,col)
    label(.066,.783,"整轮吞吐（token/s）",14,True)
    label(.547,.783,"不限速时的平均交接耗时（秒）",14,True)
    def style(ax):
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0,colors=muted,pad=6)
        ax.set_axisbelow(True)
    left = fig.add_axes([.156,.48,.32,.255])
    right = fig.add_axes([.612,.48,.33,.255])
    for ax in [left,right]:
        style(ax)
        ax.grid(axis="x",color=gray,lw=.8)
        ax.set_ylim(-.52,2.52)
    groups = [(old,"H","L"),(new,"H","B"),(new,"U","R")]
    left.set_yticks([2,1,0],["旧版","新版 · 第一次","新版 · 复测"])
    left.set_xlim(0,max(g[a]["tps"] for g,a,_ in groups)*1.22)
    for j,(group,a,b) in enumerate(groups):
        for arm,offset,color in [(a,.17,blue),(b,-.17,orange)]:
            x=group[arm]["tps"]
            left.barh(2-j+offset,x,height=.28,color=color)
            left.text(x+3,2-j+offset,f"{x:.1f}",color=color,va="center",weight="bold")
    right.set_yticks([2,1,0],["旧版","新版 · 首次","新版 · 复测"])
    right.set_xlim(0,7)
    for j,(group,a,_) in enumerate(groups):
        x=0
        for field,color in [("pre_ms","#34526b"),("receive_ms","#eda84a"),("h2d_ms","#139384")]:
            w=group[a][field]/1000
            right.barh(2-j,w,left=x,height=.48,color=color)
            x+=w
        right.text(x+.1,2-j,f"{x:.2f}",va="center",weight="bold",color=ink)
    for x,c,s in [(.566,"#34526b","入队至响应头"),(.73,"#eda84a","收包"),(.825,"#139384","收完至就绪")]:
        label(x,.736,"■  "+s,10,True,c)
    label(.066,.381,"新版逐秒吞吐（过去 10 秒的均值，token/s）",14,True)
    bottom=fig.add_axes([.079,.115,.86,.223])
    style(bottom)
    bottom.grid(axis="y",lw=.8,color=gray)
    for arm,col,ls in [("H",blue,"-"),("U",blue,"--"),("B",orange,"-"),("R",orange,"--")]:
        t,val=rolling(root/"events",arm)
        bottom.plot(t,val,color=col,ls=ls,lw=1.9,alpha=1 if ls=="-" else .72)
    bottom.set_ylim(bottom=0)
    bottom.set_xlim(left=0)
    bottom.set_xlabel("距正式投放的时间（秒）",color=muted)
    label(.66,.383,"实线为第一次，虚线为交换顺序后的复测",10,c=muted)
    fig.savefig(root/"throughput.png",dpi=180)


if __name__ == "__main__":
    plot(Path(sys.argv[1]))
