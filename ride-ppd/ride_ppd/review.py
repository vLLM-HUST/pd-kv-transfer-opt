"""Independent, CPU-only audits of arrivals, cache, handoffs and routing.

The paper score and bins here are used exclusively to CHECK the decisions
already made on hardware. The online implementation imports the upstream engine.
"""
from array import array
from collections import defaultdict
from hashlib import sha256
import gzip
import json
import math
from pathlib import Path
import random
import sys

from .common import CFG, BYTES
from .evidence import audit, read, union

RATES = (.5,1,2,4,6,8,10,12,16,20)
FIRST = {"small":(128,128), "large":(1024,1024)}
REST = {"tiny":(16,32), "short_gen":(32,256), "long_gen":(32,512),
        "very_long_gen":(64,1024), "small_bal":(64,64), "mid_bal":(128,128),
        "mid_paste":(256,64), "big_paste":(512,64), "huge_paste":(1024,32)}


def discretize(h, n, y, q):
    size = "small" if h <= 512 else "large" if h <= 4096 else "huge"
    if n*4 < y:
        key = ("tiny" if y<=64 else "short_gen" if y<=256 else
               "long_gen" if y<=512 else "very_long_gen")
    elif n <= 2*y:
        key = "small_bal" if n <= 64 else "mid_bal"
    else:
        key = "mid_paste" if n<=256 else "big_paste" if n<=512 else "huge_paste"
    rate = min(RATES,key=lambda x:(abs(x-q),-x))
    return size, key, rate


def plan_times(seed,q,limit=None):
    rng=random.Random(seed)
    t=0.
    times=[]
    while limit is None or len(times)<limit:
        t+=rng.expovariate(q)
        if not limit and t>=10:
            break
        times.append(round(t*1e9))
    return times


def check_times(root, rows, required):
    path=Path(root)/"times.u64.gz"
    if not path.exists() and not required:
        return
    with gzip.open(path,"rb") as f:
        for r in rows:
            ts=array("Q",f.read(8*r["out"]))
            if sys.byteorder=="big":
                ts.byteswap()
            assert len(ts)==r["out"] and (ts[0],ts[-1])==(r["first"],r["last"])
            gaps=[b-a for a,b in zip(ts,ts[1:])]
            assert min(gaps,default=0)>=0 and max(gaps,default=0)==r["gap"]
            assert ts[-1]<=r["until"] and len(ts)==r["ontime"]
        assert not f.read(1)


def check_arrivals(facts,m):
    real=m["workload"]=="share"
    planned=plan_times(m["seed"],m["qps"],m["sessions"] if real else None)
    t1=[f for f in facts if f["turn"]==1]
    assert len(t1)==m["sessions"]==len(planned)
    assert [x["session"] for x in t1]==list(range(len(t1)))
    for req,t in zip(t1,planned):
        assert abs(req["planned"]-m["origin"]-t)<=1
    if not real:
        c,w=m["workload"].split("_",1)
        assert len(facts)==2*len(t1)
        assert all((r["add"],r["out"])==(FIRST[c] if r["turn"]==1 else REST[w]) for r in facts)
    assert len(facts)==m["planned_requests"]
    for r in facts:
        assert r["id"]==f'{m["arm"]}-{r["session"]}-{r["turn"]}'
        assert r["seed"]==(m["seed"]+1009*r["session"]+r["turn"])%(2**31)
        assert r["until"]-r["begin"]==1800*10**9


def route(f,e,m,table,starts):
    a=e["route"]
    assert a["qps"]==a["count"]/max(1,(a["decision"]-m["origin"])/1e9)
    dynamic=m["mode"] in ("dynamic","source")
    if f["turn"]==1 or not dynamic:
        expected="first" if f["turn"]==1 else m["mode"]
        assert f["rule"]==expected
        return {}
    h,n,y,q=f["hist"],f["add"],f["target"],a["qps"]
    size,kind,rate=discretize(h,n,y,q)
    s="large" if size=="huge" else size
    assert a["key"]==[s,kind,rate] and a["size"]==size
    score=table[s,kind,rate]
    assert math.isclose(score,a["score"],rel_tol=1e-12,abs_tol=1e-12)
    paper=score>0
    source=paper or n<512
    assert a["default512"]==source
    bypass=m["mode"]=="source" and n<512
    assert a["local"]==(source if m["mode"]=="source" else paper)
    assert a["rule"]==("bypass" if bypass else "borrow" if size=="huge" else "lookup")
    nominal=discretize(h,n,y,m["qps"])[-1]
    past_first=starts[a["count"]]
    observed_first=past_first/max(1,(a["decision"]-m["origin"])/1e9)
    first_rate=discretize(h,n,y,observed_first)[-1]
    # Only counterfactual QPS bins may be unmeasured. The actual look-up
    # above must index the measured table and match the recorded score.
    def alternative(k):
        return table[s,kind,k]>0 if (s,kind,k) in table else None
    return dict(cls=size,kind=kind,rate=rate,score=score,source=source,paper=paper,
                nominal_rate=nominal,nominal=alternative(nominal),
                session_rate=first_rate,session_only=alternative(first_rate))


def measure(d, table=None, timestamps=False):
    d=Path(d)
    assert (d/"done").is_file()
    rows,ev,m=read(d)
    p,facts=audit(rows,ev,m)
    assert p==json.loads((d/"summary.json").read_bytes())
    assert m["arm"]==d.name==m["status"]["arm"]
    assert m["mode"]==m["status"]["mode"]
    check_times(d, rows, timestamps)
    check_arrivals(facts,m)
    events=defaultdict(dict)
    sends=[[],[]]
    starts=[]
    seen=0
    [epoch]=[x for x in ev if x["event"]=="begin"]
    assert epoch["origin"]==m["origin"] and epoch["mode"]==m["mode"]
    for e in ev:
        k=e["event"]
        if k=="finish":
            events[e["rid"]][e["inst"][0]+"_finished"]=e["ns"]
            continue
        if k=="step":
            if e["inst"].startswith("D"):
                events[e["rid"]].setdefault("D_concurrent",e["dec"])
            continue
        if k=="begin":
            continue
        assert k in ("route","send","recv","stage","load","pdone","dto","dfirst","dend")
        if k=="route":
            assert e["count"]==len(starts)
            starts.append(seen)
            seen+=int(e["turn"]==1)
        bucket=events[e["rid"]]
        assert k not in bucket
        bucket[k]=e
    assert len(starts)==len(facts)
    last,prev_p={},{}
    for x in facts:
        i=x["session"]
        e=events.pop(x["id"])
        x.update(route(x,e,m,table,starts))
        x["D_concurrent"]=e["D_concurrent"]
        x["D_post"]=e["dto"]["ns"]
        x["D_finished"]=e["D_finished"]
        if not x["local"]:
            x["P_post"]=e["route"]["ns"]
            x["P_finished"]=e["P_finished"]
        x["D_loss"]=x["potential"]-x["D_apc"]
        x["D_tail"]=x["hist"]-x["potential"]
        if x["turn"]==1:
            assert x["prompt"]==x["added"] and x["prefix"]==sha256(b"").hexdigest()
            assert x["D_apc"]==0
        else:
            x["follow_gap"]=(x["begin"]-last[i]["end"])/1e6
        if x["local"]:
            assert x["D_work"]==x["add"]+x["D_tail"]+x["D_loss"]
        else:
            s=e["send"]
            lane=x["lane"]
            sends[lane].append((s["begin"],s["ns"]))
            assert s["rate"]==int(1e9*CFG["gbps"])
            assert s["due"]-s["first"]>=s["size"]*8/CFG["gbps"]-1
            assert e["recv"]["end"]>=e["send"]["due"]
            assert e["stage"]["begin"]<=e["stage"]["dma_end"]<=e["stage"]["ns"]
            assert e["load"]["ns"]<=e["dfirst"]["ns"]
            assert x["D_work"]==1 and x["D_ext"]==x["n"]-x["D_apc"]-1
            page=CFG["block_size"]
            x["P_loss"]=prev_p.get(i,0)//page*page-x["P_apc"]
            assert x["P_loss"]>=0
            prev_p[i]=x["n"]
        x["ttft"]=(x["first"]-x["begin"])/1e6
        x["elapsed"]=(x["end"]-x["begin"])/1e6
        x["front_in"]=(e["route"]["ns"]-x["begin"])/1e6
        x["front_out"]=(x["first"]-e["dfirst"]["ns"])/1e6
        x["dto_first"]=(e["dfirst"]["ns"]-e["dto"]["ns"])/1e6
        if not x["local"]:
            x["p_api"]=(e["pdone"]["ns"]-e["route"]["ns"])/1e6
            x["handoff"]=(e["dto"]["ns"]-e["pdone"]["ns"])/1e6
        else:
            x["local_dispatch"]=(e["dto"]["ns"]-e["route"]["ns"])/1e6
        parts=sum(x.get(k,0) for k in ("front_in","local_dispatch","p_api","handoff","dto_first","front_out"))
        assert abs(x["ttft"]-parts)<1e-6
        last[i]=x
    assert not events
    for spans in sends:
        assert sum(b-a for a,b in spans)==union(spans)
    p["both_sec"]=sum(union(spans) for spans in sends)/1e9-p["active_sec"]
    in_transit=peak=0
    for e in ev:
        if e["event"]=="stage":
            in_transit+=e["size"]
            peak=max(peak,in_transit)
        if e["event"]=="send":
            in_transit-=e["size"]
            assert in_transit>=0
    assert in_transit==0
    p["queued_peak_bytes"]=peak
    p["identity"]=epoch["config"]
    return p,facts,m


def matched(list_of_arms):
    ref=list_of_arms[0]
    out=[]
    for arm in list_of_arms[1:]:
        p,f,m=arm
        assert p["output"]==ref[0]["output"] and p["completed"]==ref[0]["completed"]
        for k in ("qps","workload","seed","sessions","offset","count","slo"):
            assert m.get(k)==ref[2].get(k)
        changed=inputs=0
        for a,b in zip(ref[1],f,strict=True):
            for k in ("session","turn","seed","add","added","hist","n","target","out","lane"):
                assert a[k]==b[k], (k,a["id"],b["id"])
            if a["turn"]==1:
                assert a["planned"]-ref[2]["origin"]==b["planned"]-m["origin"]
            changed+=a["answer"]!=b["answer"]
            inputs+=a["prompt"]!=b["prompt"]
        out.append(dict(left=ref[2]["arm"], right=m["arm"], output=p["output"], requests=len(f),
                        changed_answers=changed,changed_contexts=inputs,
                        relative_tps=p["throughput"]["tokens_per_sec"]/ref[0]["throughput"]["tokens_per_sec"]-1))
    return out
