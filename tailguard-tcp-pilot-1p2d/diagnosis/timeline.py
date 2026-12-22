"""Render aligned, fixed 300-second panels and verify the zero-output interval."""
from rebuild import HERE, NS, records, write
import csv
import json
from collections import Counter
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def trace(root):
    def table(name):
        with (root/name).open() as f:
            return list(csv.DictReader(f))
    client=list(records(root/"client.jsonl.gz"))
    t0=next(r["window_start"] for r in client if "window_start" in r)
    events=sorted((e for p in root.glob("events-*.gz") for e in records(p)),key=lambda e:e["ts_ns"])
    blocked={r["p_id"]:r["id"] for r in client if r.get("state")=="failed" and "p_id" in r}
    holds={}
    last=0
    denials=Counter()
    for x in events:
        t=(x["ts_ns"]-t0)/NS
        rid=x.get("request","").split("-0-")[0]
        if x["event"]=="prefill_end" and rid in blocked:
            holds[rid]=dict(id=blocked[rid],start=t,blocks=len(x["ids"]),stop=None)
        if x["event"]=="release" and rid in holds:
            holds[rid]["stop"]=t
        if x["event"]=="tick" and 0<=t<420:
            if x["work"]:
                last=t
                denials.clear()
            elif x["denial"]:
                denials[tuple(x["denial"])]+=1
    m={"failed_holds":list(holds.values()),"last_nonempty_tick_s":last,
       "trailing_denials":denials.most_common(5)}
    for key in ["P0","D0","D1"]:
        m[key+"_last_sample_s"]=max((x["step_ns"]-t0)/NS for x in events if x["event"]=="sample_step"
                and x["instance"]==key and x["requests"] and 0<=(x["step_ns"]-t0)/NS<420)
    rows=[]
    for i,(r,s) in enumerate(zip(table("pressure.csv"),table("seconds.csv"),strict=True)):
        failed=sum(y["blocks"]*max(0,min(i+1,y["stop"] or 300)-max(i,y["start"])) for y in holds.values())
        rows.append(dict(second=i,failed=failed,pinned=float(r["pinned"]),free=float(r["free"]),
                         waiting=float(r["waiting_n"]),tokens=int(s["D0_tokens"])+int(s["D1_tokens"]),
                         query=float(r["query_s"]),runner=float(r["runner_s"])))
    for lo,hi in ((0,35),(0,200),(200,300),(210,300),(0,300)):
        m[f"{lo}-{hi}"]={k:sum(x[k] for x in rows[lo:hi]) for k in rows[0] if k!="second"}
    write(root/"timeline.csv",rows)
    (root/"tail.json").write_text(json.dumps(m,indent=2)+"\n")
    return rows,holds


if __name__=="__main__":
    fig,axes=plt.subplots(4,2,sharex=True,sharey="row",figsize=(11,7.6))
    fig.subplots_adjust(top=.85,left=.14,right=.97,bottom=.1,hspace=.24,wspace=.13)
    fig.text(.055,.94,"Prefill capacity and downstream output",fontsize=18,weight="bold",color="#18354d")
    fig.text(.055,.898,"5-second means   /   Blue: other pending handoffs     Red: failed handoffs     Green: available blocks",color="#405872")
    for col,a in enumerate("AB"):
        rows,holds=trace(HERE/a)
        x=list(range(0,300,5))
        def avg(k):
            return [sum(y[k] for y in rows[i:i+5])/5 for i in x]
        ax=axes[0,col]
        ax.set_title(a+"    "+("5" if a=="A" else "1")+" Gbps",loc="left",weight="bold")
        ax.stackplot(x+[300],*[ys+[ys[-1]] for ys in (avg("failed"),
            [max(0,p-f) for p,f in zip(avg("pinned"),avg("failed"))],avg("free"))],
            step="post",colors=["#bd432b","#799ac4","#69b69e"])
        ax.set_ylim(0,175)
        for j,k in enumerate(["waiting","runner","tokens"],1):
            axes[j,col].bar(x,avg(k),width=4.8,align="edge",color="#254e75")
        for j,label in enumerate(["KV blocks","P waiting","P runner\ns / s","D output\ntokens / s"]):
            ax=axes[j,col]
            for h in holds.values():
                ax.axvline(h["start"],ls=":",lw=1,color="#952f1c")
            ax.set_xlim(0,300)
            ax.set_xticks(range(0,301,60))
            ax.spines[["left","top","right"]].set_visible(False)
            ax.tick_params(length=0,pad=4)
            if not col:
                ax.set_ylabel(label,rotation=0,ha="right",va="center",labelpad=10)
        axes[3,col].set_xlabel("Observation time (s)")
    fig.savefig(HERE/"timeline.png",dpi=150)
