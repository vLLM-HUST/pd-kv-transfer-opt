"""Run from diagnosis/ with Python 3.11 or later. No accelerator required."""
from pathlib import Path
import os
import sys
import csv
import json
from statistics import mean

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
import report
from window import NS, records, stats
from collections import Counter,defaultdict


def write(path,rows):
    with path.open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=sorted(set().union(*(r.keys() for r in rows))),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def diagnose(root):
    client=list(records(root/"client.jsonl.gz"))
    start=next(r["window_start"] for r in client if "window_start" in r)
    end=start+300*NS
    calls={r["id"]:r for r in client if start<=r.get("start",0)<end}
    ids={r[k]:key for key,r in calls.items() for k in ("p_id","d_id") if k in r}
    def resolve(rid):
        return ids.get(rid.split("-0-")[0])
    log=sorted((e for path in root.glob("events-*.gz") for e in records(path)),key=lambda e:e["ts_ns"])
    layout=next(e for e in log if e["event"]=="layout" and e["instance"]=="P0")
    assert len(set(layout["sizes"]))==1
    size=layout["sizes"][0]/layout["blocks"]
    seconds=[Counter() for _ in range(300)]
    def add(a,b,k,scale=1):
        a,b=max(a,start),min(b,end)
        while a<b:
            i=(a-start)//NS
            stop=min(b,start+(i+1)*NS)
            seconds[i][k]+=(stop-a)/NS*scale
            a=stop
    times=defaultdict(dict)
    apc=defaultdict(Counter)
    transfers=defaultdict(list)
    tp=defaultdict(list)
    releases={}
    holds={}
    ticks=[]
    for e in log:
        kind=e["event"]
        t=e["ts_ns"]
        role=e["instance"]
        raw=e.get("request","")
        key=resolve(raw)
        if kind=="apc" and key:
            a=apc[role]
            a["total"]+=1
            a["enabled"]+=int(e["enabled"] and not e["skip"])
            a[e["first"]]+=1
            a["attention"]+=int(e["hits"][0]>0)
            a["state"]+=int(any(e["hits"][1:]))
            a["joint"]+=int(e["selected"]>0)
        if role!="P0":
            if key and kind=="received":
                transfers[key].append(e)
            continue
        if kind=="tick":
            ticks.append(e)
        elif kind=="store_load":
            add(e["begin"],t,"load_rank"+str(e["rank"])+"_s")
        elif kind=="sample_step":
            add(e["begin"],e["step_ns"],"runner_s")
            for rid in e["requests"]:
                if rid in calls:
                    times[rid]["sample_ns"]=e["step_ns"]
        elif kind=="prefill_end":
            holds[raw]=e
        elif kind=="release":
            releases[raw]=e
        elif kind=="sent" and key:
            tp[key].append(e)
        elif kind=="schedule":
            for rid in e["scheduled"]:
                k=resolve(rid)
                if k:
                    times[k].setdefault("admit_ns",t)
        if key and kind in ("prefill_end","release","ack"):
            times[key][kind+"_ns"]=t
            if kind=="prefill_end":
                times[key]["blocks"]=len(e["ids"])
            if kind=="release":
                times[key]["returned"]=e["returned"]
    for key in calls:
        r=times[key]
        r["state"]=calls[key]["state"]
        if "release_ns" in r and key not in tp:
            # The consumer did not pull. A native expiry can still emit
            # finished_sending after the observation window.
            r["expiry_ns"]=r.pop("release_ns")
            r["expiry_callback_ns"]=r.pop("ack_ns",None)
        if len(tp[key])==2:
            r["d2h_start_ns"]=min(e["d2h_start"] for e in tp[key])
            r["send_start_ns"]=min(e["send_start"] for e in tp[key])
            r["send_end_ns"]=max(e["ts_ns"] for e in tp[key])
        if len(transfers[key])==2:
            r["d_ready_ns"]=max(e["ts_ns"] for e in transfers[key])
        if "release_ns" in r:
            r["hold_ms"]=(r["release_ns"]-r["prefill_end_ns"])/1e6
            if "ack_ns" in r:
                r["ack_free_ms"]=(r["release_ns"]-r["ack_ns"])/1e6
            if "send_end_ns" in r:
                for k,a,b in (("before_send","prefill_end","send_start"),("sending","send_start","send_end"),
                              ("after_send","send_end","release")):
                    r[k+"_ms"]=(r[b+"_ns"]-r[a+"_ns"])/1e6
                    add(r[a+"_ns"],r[b+"_ns"],k+"_blocks",r["blocks"])
    # At every allocation check, observed availability includes all evictable pages.
    # Hold the observed request order and requirement fixed for the capacity test.
    counts=Counter()
    rejection=defaultdict(Counter)
    for i,e in enumerate(ticks):
        a=e["begin"]
        b=e["ts_ns"]
        if b<start or a>=end:
            continue
        why=e["why"]
        counts[why]+=1
        add(a,b,"scheduler_s")
        add(a,b,"query_s",e["query"]/max(1,b-a))
        add(a,b,"inside_"+why+"_s")
        # Inter-decision span is an estimate, cut at the next scheduler entry.
        z=min(end,ticks[i+1]["begin"] if i+1<len(ticks) else b)
        z=max(b,z)
        add(a,z,"span_"+why+"_s")
        for field in ("waiting_n","pinned","exclusive","free","evictable","owners"):
            add(a,z,field,e[field])
        if e["work"]==0 and e["waiting_n"]:
            add(a,b,"empty_step_s")
        if why=="allocation":
            raw,mode,required,free,watermark,reserved=e["denial"]
            short=required+reserved-free
            assert short>0
            key=resolve(raw)
            add(a,b,"check_"+mode+"_s")
            if e["work"]==0:
                add(a,b,"no_work_capacity_s")
            if short<=watermark:
                add(a,b,"watermark_only_s")
            if short<=e["exclusive"]:
                add(a,b,"recoverable_s")
            if key:
                r=times[key]
                r["denials"]=r.get("denials",0)+1
                r["inside_denial_ms"]=r.get("inside_denial_ms",0)+(b-a)/1e6
                r["max_deficit"]=max(r.get("max_deficit",0),short)
                rejection[key]["last"]=b
                rejection[key].setdefault("first",a)
    for key,r in rejection.items():
        times[key]["denial_span_ms"]=(r["last"]-r["first"])/1e6
    keys=sorted(set().union(*(r.keys() for r in seconds)))
    write(root/"pressure.csv",[dict(second=i,**{k:r[k] for k in keys}) for i,r in enumerate(seconds)])
    write(root/"lifecycle.csv",[dict(id=k,**v) for k,v in sorted(times.items())])
    metrics=dict(layout=layout,bytes_per_rank_block=size,apc=apc,counts=counts,
                 sums={k:sum(s[k] for s in seconds) for k in keys},
                 release_count=sum("release_ns" in r for r in times.values()),
                 release_missing=[k for k,r in times.items() if "release_ns" not in r])
    for k in sorted(set().union(*(r.keys() for r in times.values()))):
        if not k.endswith("_ns") and k!="state":
            metrics[k]=stats([r[k] for r in times.values() if k in r])
    metrics["pinned_gib_per_rank"]=metrics["sums"]["pinned"]/300*size/2**30
    (root/"pressure.json").write_text(json.dumps(metrics,indent=2)+"\n")
    print(root.name,counts,apc,metrics["release_count"])


if __name__=="__main__":
    os.chdir(HERE)
    report.HERE=HERE
    if len(sys.argv)>1:
        arm=sys.argv[1]
        report.aggregate(HERE/arm,5 if arm=="A" else 1)
        diagnose(HERE/arm)
    else:
        report.compare()
        for arm in "AB":
            diagnose(HERE/arm)
