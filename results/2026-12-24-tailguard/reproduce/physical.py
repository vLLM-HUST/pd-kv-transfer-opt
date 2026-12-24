"""Static checks, not a simulator. No inferred saved time or inferred service rate.

All ordering tests except the analysis window boundaries use the producer's clock.
An opportunity requires a whole allocator check, exclusive pages and integer capacity.
"""
from collections import defaultdict, Counter
import math
import numpy as np
import pandas as pd
NS=10**9
GIB=1<<30
B_PHYS=21217280
def to_csv(df,path):
    df.to_csv(path,index=False,lineterminator="\n",float_format="%.9g")

def static(tag,df,extra,out):
    start,stop=extra["start"],extra["stop"]
    sched=extra["sched"];resolve=extra["resolve"]
    layout,=extra['layouts']
    assert layout["blocks"]==173 and set(layout["chunks"])=={2048}
    assert set(layout["sizes"])=={173*B_PHYS}
    assert layout["groups"]==["FullAttentionSpec"]+["MambaSpec"]*3
    table=df.set_index("id").to_dict(orient="index")
    ready={}
    abnormal=[]
    for k,e in extra["hold"].items():
        if e["ts_ns"]<start or e["ts_ns"]>=stop:continue
        i=resolve(k);h=e["ts_ns"]
        sends=extra["send"].get(k,[])
        length=len(e["ids"])
        assert e["delayed"] and length==len(set(e["ids"])) and 0 not in e["ids"]
        if not sends:
            assert extra["req"][i]["state"]=="failed" and extra["req"][i]["error"]=="ServerDisconnectedError"
            abnormal.append(h)
            ready[k]=dict(i=i,b=length,h=h,ok=False)
        else:
            assert len(sends)==2
            row=table[i]
            assert length==row['blocks']
            r=extra["release"][k]["ts_ns"]
            s1=min(v["d2h_start"] for v in sends)
            s2=max(v["d2h_start"] for v in sends)
            g=max(v["d2h_end"] for v in sends)
            w=max(v["ts_ns"] for v in sends)
            assert h<=s1<=s2<=g<=w<=r
            # At most 3 recurrent state IDs, position overlap across ranks unknown.
            # Restrict the count to historical attention pages only; ignore any transient extra state blocks.
            na=math.ceil((row["prompt"]-1)/2048)
            min_hist=max(0,na-row["attn_miss_r0"]-row["attn_miss_r1"])
            max_hist=max(0,na-max(row["attn_miss_r0"],row["attn_miss_r1"]))
            assert length>=na+3 and 0<=min_hist<=max_hist<=length-3
            ready[k]=dict(i=i,h=h,s1=s1,s2=s2,g=g,w=w,r=r,b=length,ok=True,
                          lo=min_hist,hi=max_hist,all_lo=int(row["unused_min"]),
                          all_hi=int(row["unused_max"]),dest=row["decode"],
                          size=int(row["wire_B"]),phit=row["p_hit"]/row["prompt"],
                          pback=int(row["p_hit"]//2048))
    first=min(abnormal+[stop])
    trans=extra["transitions"]
    j=0;live={};last=0;rows=[];cases=[]
    # Stable integer ID for anonymous, censored heads. No API ID is exported.
    heads={}
    # Duration of failed allocator calls is distinct from queueing time.
    for e in extra["ticks"]:
        b,t=e["begin"],e["ts_ns"]
        assert b>=last and b<=t
        last=t
        while j<len(trans) and trans[j][0]<=t:
            at,kind,k=trans[j]
            if kind=="prefill_end":
                live[k]=len(extra["hold"][k]["ids"])
            else:
                live.pop(k,None)
            j+=1
        if e["why"]!="allocation":continue
        rid,why,need,free,wm,res=e["denial"]
        assert why=="full" and wm==0 and res==0 and need>free and free==e['free']
        assert sum(live.values())==e['exclusive']==e['pinned'] and len(live)==e["owners"]
        assert len({i for k in live for i in extra["hold"][k]["ids"]})==e["pinned"]
        assert all(k in ready for k in live)
        dt=(min(t,stop)-max(b,start))/NS
        head=heads.setdefault(rid,resolve(rid) or "censored-"+str(len(heads)))
        members=[ready[k] for k in live]
        ok=[x for x in members if x["ok"]]
        lost=sum(x["b"] for x in members if not x["ok"])
        required=need-free
        # The call start is a conservative availability cut. The precise instant within a tick
        # is unknown. All eligible credits below are mutually disjoint per strategy.
        g=[x for x in ok if x["g"]<=b]
        pre=[x for x in ok if x["g"]>b]
        done=sum(x["b"] for x in ok if x["w"]<=b)
        snap=sum(x["b"] for x in g)
        total=sum(x["b"] for x in ok)
        assert required<=lost+total
        vals=dict(stranded=lost,sent=done,snapshot=snap,snapshot_end=sum(x["b"] for x in ok if x["g"]<=t),
                  normal=total,both_plan=snap+sum(x["lo"] for x in pre if x["s2"]<=b),
                  early_attn_lo=snap+sum(x["lo"] for x in pre),
                  early_attn_hi=snap+sum(x["hi"] for x in pre),
                  early_all_lo=snap+sum(x["all_lo"] for x in pre),
                  d0=sum(x["b"] for x in ok if x["dest"]=="D0"),
                  d1=sum(x["b"] for x in ok if x["dest"]=="D1"),
                  hi95=sum(x["b"] for x in ok if x["phit"]>=.95),
                  lo95=sum(x["b"] for x in ok if x["phit"]<.95),
                  small=sum(x["b"] for x in ok if x["size"]==106332160),
                  prior_to_first_copy=sum(x["b"] for x in ok if b<x["s1"]),
                  max_single=max([x["b"] for x in ok]+[0]),
                  len_pre=len(pre))
        assert done<=snap<=vals["both_plan"]<=vals["early_attn_lo"]<=vals["early_attn_hi"]<=total
        for ms in [10,50,100,250,500,1000,2000]:
            delay=ms*10**6
            vals["snapshot_"+str(ms)]=sum(x["b"] for x in ok if x["g"]+delay<=b)
            vals["early_"+str(ms)]=snap+sum(x["lo"] for x in pre if x["h"]+delay<=b)
        # One-transaction choices. All actions grant the actual normal claim only, with no failure discount.
        for rule,keyfn in {
                 "oldest":lambda x:x["h"],"smallest":lambda x:(x["size"],x["h"]),
                 "largest":lambda x:(-x["size"],x["h"]),"longest":lambda x:(-x["b"],x["h"]),
                 "ratio":lambda x:(-x["b"]/x["size"],x["h"])}.items():
            pick=min(ok,key=keyfn,default=None)
            vals["pick_"+rule]=pick["b"] if pick else 0
            vals["cost_"+rule]=pick["size"] if pick else 0
        dt0=max(0,min(t,first,stop)-max(b,start))/NS
        row=dict(tag=tag,sec=(b-start)/NS,dt=dt,before_s=dt0,head=head,work=e["work"],
                 need=need,free=free,gap=required,waiting=e["waiting_n"],pinned=e["pinned"],
                 live="|".join(x["i"] for x in members),**vals)
        rows.append(row)
        if dt0>0 and required>snap and vals["early_attn_lo"]>=required and e["work"]==0 and not lost:
            if len(cases)<1 or cases[-1]["head"]!=head:
                cases.append(dict(head=head,at_s=(b-start)/NS,need=need,free=free,snapshot=snap,
                        early=vals["early_attn_lo"],inflight="|".join(x["i"] for x in members),
                        detail=" | ".join(f"{x['i']} {x['b']}held {x['lo']}hist {x['size']/1e6:.3f}MB age{(b-x['h'])/NS:.4f}s toD2H{(x['g']-b)/NS:.4f}s" for x in members)))
    a=pd.DataFrame(rows)
    # Summaries by wall time, first failed check for each distinct head, and unique occupancy state.
    # Distinct states are diagnostic only. They are NOT independent statistical trials.
    a["remaining"]=(a.gap-a.stranded).clip(lower=0)
    a["step_s"]=(a.remaining>0)*a.dt
    a["joint_gap"]=(a.remaining-a.snapshot).clip(lower=0)
    a["which"]=np.select([a.remaining==0,a.sent>=a.remaining,a.snapshot>=a.remaining,
             a.both_plan>=a.remaining,a.early_attn_lo>=a.remaining],
             ["stranded","sent","snapshot","both_plan","earlier_attn"],default="other")
    outrows=[]
    for population,x,wt,deficit in [
        ("window",a,"dt","gap"),("no_work",a[a.work==0],"dt","gap"),
        ("pre_fault",a[a.before_s>0],"before_s","gap"),
        ("pre_fault_idle",a[(a.before_s>0)&(a.work==0)],"before_s","gap"),
        ("after_stranded",a[a.remaining>0],"dt","remaining"),
        ("after_stranded_idle",a[(a.work==0)&(a.remaining>0)],"dt","remaining"),
        ("after_stranded_snapshot",a[a.joint_gap>0],"dt","remaining"),
        ("pre_fault_after_snapshot",a[(a.before_s>0)&(a.joint_gap>0)],"before_s","remaining")]:
        if not len(x):continue
        y=x.drop_duplicates("head")
        z=x.drop_duplicates(["head","live","free","need"])
        r=dict(tag=tag,population=population,first_fault_s=(first-start)/NS,calls=len(x),
               heads=len(y),states=len(z),duration_s=x[wt].sum(),
               gap_mean=np.average(x[deficit],weights=x[wt]),max_gap=x[deficit].max())
        for rule in list(vals)+["n8","n16","n24","n32","n48","n50","n64","n68","n101"]:
            if rule=="len_pre" or rule.startswith("cost_"):continue
            val=int(rule[1:]) if rule[0]=="n" and rule[1:].isdigit() else x[rule]
            yes=x[deficit]<=val
            r[rule+"_s"]=x.loc[yes,wt].sum()
            r[rule+"_heads"]=int(yes.loc[y.index].sum())
            r[rule+"_states"]=int(yes.loc[z.index].sum())
        for rule in ["snapshot","both_plan","early_attn_lo","early_attn_hi","early_all_lo"]:
            after=(x[deficit]-x[rule]).clip(lower=0)
            r[rule+"_left_peak"]=after.max()
            idx=np.argsort(after.to_numpy())
            pos=np.searchsorted(np.cumsum(x[wt].to_numpy()[idx]),.9*x[wt].sum())
            r[rule+"_left_p90"]=after.to_numpy()[idx[pos]]
            for add in [8,16,24,32,48]:
                r[f"{rule}_plus_{add}_s"]=x.loc[after<=add,wt].sum()
        outrows.append(r)
    to_csv(pd.DataFrame(cases),out/("instances_"+tag+".csv"))
    # Fold consecutive identical state/cut observations for audit, avoid publishing request hashes.
    keep=["sec","dt","before_s","head","work","need","free","gap","waiting","pinned","live","stranded",
          "normal","sent","snapshot","both_plan","early_attn_lo","early_attn_hi","early_all_lo",
          "d0","d1","hi95","lo95","small","prior_to_first_copy","max_single","remaining","joint_gap","which"]
    k=a[keep].copy()
    cols=[c for c in keep if c not in ("sec","dt","before_s")]
    group=(k[cols].ne(k[cols].shift()).any(axis=1)).cumsum()
    k["calls"]=1
    s=k.groupby(group).agg({c:("sum" if c in ("dt","before_s","calls") else "first") for c in k})
    to_csv(s,out/("exposure_"+tag+".csv"))
    print(tag, "failure", (first-start)/NS, "detailed", len(a), len(s))
    print(a.groupby("which").dt.sum())
    print(pd.DataFrame(outrows)[["population","duration_s","normal_s","sent_s","snapshot_s","both_plan_s","early_attn_lo_s","early_attn_hi_s"]].round(3).to_string(index=False))
    return outrows