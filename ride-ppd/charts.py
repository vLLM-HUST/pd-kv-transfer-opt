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


def share(a):
    """Every ordinate is a real streamed token or a completed request."""
    from capacity import token_stamps
    from compare import accepted
    from ride_ppd.evidence import read as events
    from matplotlib.ticker import PercentFormatter
    import bisect
    primary="stable1r" if (a.raw/"out/stable1r001/times.u64.gz").exists() else "sg1r"
    paths=[(primary+"000","PD · 整段传输","#265884","-"),
           (primary+"001","Static PPD","#008870","-"),
           (primary+"002","Dynamic PPD","#C45A20",(0,(4,3))),
           ("cutshare000","PD · 只传缺失部分","#77529C",(0,(2,2)))]
    chosen=[(accepted(a.raw,p),label,col,ls) for p,label,col,ls in paths
            if (accepted(a.raw,p)/"times.u64.gz").is_file()]
    if len(chosen)<2:
        return
    fig,(ax,bx)=plt.subplots(1,2,figsize=(12.1,5.3),gridspec_kw={"width_ratios":[1.25,1]})
    fig.subplots_adjust(left=.07,right=.98,bottom=.195,top=.723,wspace=.23)
    fig.text(.015,.954,"ShareGPT 同一批请求何时完成",weight="bold",size=16)
    lines=[]
    reference=None
    for folder,tag,c,ls in chosen:
        requests,_,m=events(folder)
        start=min(x["planned"] for x in requests if x["turn"]==1)
        times=sorted(v for seq in token_stamps(folder).values() for v in seq)
        latency=sorted((r["end"]-r["begin"])/1e9 for r in requests)
        wall=(max(r["end"] for r in requests)-start)/1e9
        identity=(len(times),m["sessions"],len(requests),m["qps"],m["seed"])
        if reference is None:
            reference=identity
        assert reference==identity
        points=range(0,len(times),50)
        xx=[0]+[(times[k]-start)/1e9 for k in points]+[wall]
        yy=[0]+[100*(k+1)/len(times) for k in points]+[100]
        line,=ax.plot(xx,yy,color=c,linestyle=ls,lw=2.1,label=tag)
        lines.append(line)
        ax.scatter([wall],[100],color=c,s=21,edgecolors="white",lw=.3,zorder=4)
        xx=[0]+latency+[max(95,latency[-1])]
        yy=[0]+[100*(i+1)/len(latency) for i in range(len(latency))]+[100]
        bx.step(xx,yy,color=c,where="post",linestyle=ls,lw=2)
        bx.scatter([30],[100*bisect.bisect_right(latency,30)/len(latency)],color=c,s=27,
                   edgecolors="white",lw=.6,zorder=4)
    tokens,sessions,n,q,seed=reference
    assert q==1
    for p,title,xlabel in ((ax,"累计生成进度","从首条计划到达开始计时（秒）"),
                          (bx,"在给定时间内完成的请求","单条请求从发出到结束（秒）")):
        p.grid(axis="y",color="#DCE5EB",lw=.85)
        p.set_title(title,loc="left",fontsize=12.5,pad=10)
        p.set_ylim(0,105)
        p.set_xlim(left=0)
        p.set_xlabel(xlabel,labelpad=6)
        p.yaxis.set_major_formatter(PercentFormatter(100))
    bx.axvline(30,color="#778591",linestyle=":",lw=1.25,zorder=1)
    bx.text(31,4,"30 秒",size=9,color="#576D7D")
    fig.legend(handles=lines,loc="upper left",bbox_to_anchor=(.005,.916),ncol=4,
               frameon=False,handlelength=3,columnspacing=1.9)
    fig.text(.015,.028,f"{sessions} 个会话，{n} 条请求，每组输出 {tokens:,} 个 token。每秒 1 个新会话，所有 P→D 共享 1 Gbit/s。右图计入全部轮次。",size=10,color="#415E71")
    save(fig,a.dest/"share.png")


def cells(a):
    from ride_ppd.review import RATES,REST
    from matplotlib.patches import Rectangle,Patch
    if not (a.data/"coverage.csv").exists():
        return
    rows=read(a.data,"coverage")
    values={(r["context"],r["kind"],float(r["qps"])):r for r in rows}
    assert len(values)==180
    fig,axes=plt.subplots(1,2,figsize=(12.5,5.65))
    fig.subplots_adjust(top=.725,left=.094,right=.99,bottom=.15,wspace=.29)
    fig.text(.012,.944,"动态路由查询了哪些实测表项",weight="bold",size=16)
    colors={"missing":"#EEF2F5","idle":"#C1D2DE","D":"#03796C","P":"#9E4F1F"}
    for j,ctx in enumerate(("small","large")):
        ax=axes[j]
        ax.set_xlim(0,len(RATES))
        ax.set_ylim(len(REST),0)
        for y,kind in enumerate(REST):
            for x,q in enumerate(RATES):
                r=values[ctx,kind,q]
                n=int(r["primary_lookups"])
                k=r["action"] if n else "idle" if int(r["measured"]) else "missing"
                ax.add_patch(Rectangle((x,y),1,1,lw=1.5,edgecolor="white",facecolor=colors[k]))
                if n:
                    ax.text(x+.5,y+.5,str(n),ha="center",va="center",color="white",
                            fontweight="bold",fontsize=10)
        ax.set_xticks([k+.5 for k in range(10)],RATES)
        ax.set_yticks([k+.5 for k in range(9)],[f"{n} / {y}" for n,y in REST.values()],fontsize=10)
        ax.set_title(["历史 ≤ 512 token","历史 > 512 token"][j],loc="left",pad=9)
        ax.set_xlabel("实测标定档位（QPS）")
        ax.spines["bottom"].set_visible(False)
    h=[Patch(fc=colors[k],label=t)for k,t in zip(colors,
        ["未测","已测，未访问","命中后选 D","命中后选 P"])]
    fig.legend(handles=h,loc="upper left",bbox_to_anchor=(.005,.913),frameon=False,
               ncol=4,columnspacing=2,handlelength=1.5)
    fig.text(.012,.017,"纵轴为标定时的新增输入 / 输出 token 数。格中数字合计正式 ShareGPT 和合成留出实验，复测不重复计入。",size=10,color="#415E71")
    save(fig,a.dest/"lookup.png")


def last_session(a):
    """Exactly partition the elapsed interval for the last session in each arm."""
    rows={r["arm"]:r for r in read(a.data,"session_end")}
    cases=(("ShareGPT",("stable1r000","cutshare000","stable1r002")),
           ("大段追加",("test2r001","cutpaste000","test2r000")))
    if not all(k in rows for _,keys in cases for k in keys):
        return
    from matplotlib.patches import Patch
    colors=("#C6D7E3","#AD5725","#03796C")
    labels=("首轮到达前及投放间隔","各轮等待首个 token","首个 token 至该轮结束")
    fig,axes=plt.subplots(1,2,figsize=(12.7,4.55))
    fig.subplots_adjust(left=.128,right=.986,bottom=.25,top=.693,wspace=.42)
    fig.text(.009,.95,"最后完成的会话花了多少时间等待首个 token",size=16,weight="bold")
    fig.legend(handles=[Patch(fc=c,label=t)for c,t in zip(colors,labels)],
               loc="upper left",bbox_to_anchor=(.002,.918),ncol=3,frameon=False)
    for ax,(label,keys) in zip(axes,cases):
        series=[rows[k] for k in keys]
        maximum=max(float(r["seconds"]) for r in series)
        ax.set_xlim(0,1.21*maximum)
        ax.set_ylim(2.5,-.55)
        ax.set_title(label+"（秒）",loc="left",fontsize=12,pad=10)
        ax.set_yticks([0,1,2],["PD 传全部 KV","PD 只传缺失 KV","Dynamic PPD"],fontsize=10)
        ax.grid(axis="x",color="#E5EBEF",linewidth=.85)
        for y,r in enumerate(series):
            t=[float(r["last_planned_s"])+float(r["last_dispatch_gaps_s"]),
               float(r["last_sum_ttft_s"]),float(r["last_sum_after_first_s"])]
            left=0
            for i,(v,c) in enumerate(zip(t,colors)):
                ax.barh(y,v,height=.56,left=left,color=c,edgecolor="none")
                if v>.122*maximum:
                    ax.text(left+.5*v,y,f"{v:.1f}",size=9,ha="center",va="center",
                            color=INK if i==0 else "white")
                left+=v
            assert abs(left-float(r["seconds"]))<1e-6
            ax.text(left+.016*maximum,y,f"{left:.2f}",va="center",ha="left",fontsize=10,weight="bold")
    fig.text(.011,.045,"从首个计划到达时刻开始计时。每行沿该组最后完成的一个会话拆分，两幅图横轴刻度不同。",size=10,color="#415E71")
    save(fig,a.dest/"last-session.png")


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--data",type=Path,default=BASE/"tables")
    p.add_argument("--dest",type=Path,default=BASE/"figures")
    p.add_argument("--font")
    p.add_argument("--raw",type=Path,default=BASE/"raw")
    a=p.parse_args()
    a.dest.mkdir(exist_ok=True,parents=True)
    configure(a.font)
    interference(a)
    share(a)
    cells(a)
    last_session(a)


if __name__=="__main__":
    main()
