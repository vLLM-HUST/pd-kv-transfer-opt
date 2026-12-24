"""Classify observed capacity deficits by location of outstanding handoffs."""
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from rebuild import HERE, NS, records, write, stats


def analyze(root):
    cli=list(records(root/"client.jsonl.gz"))
    start=next(r["window_start"] for r in cli if "window_start" in r)
    end=start+300*NS
    events=sorted((e for f in root.glob("events-*.gz") for e in records(f)
                   if e["instance"]=="P0"),key=lambda e:e["ts_ns"])
    sends=defaultdict(list)
    for e in events:
        if e["event"]=="sent":
            sends[e["request"]].append(e)
    release_rows=[e for e in events if e['event']=='release']
    live={}
    times=Counter()
    phases=Counter()
    transitions=Counter()
    stalls=[]
    last_fail={}
    for e in events:
        t=e["ts_ns"]
        kind=e["event"]
        if kind=="prefill_end" and e["delayed"]:
            live[e["request"]]=e["ids"]
        if kind=="release":
            live.pop(e["request"],None)
        if kind=="schedule":
            for rid in e["scheduled"]:
                if rid in last_fail:
                    fail=last_fail.pop(rid)
                    prev,need=fail
                    transitions["later_scheduled"]+=1
                    returned=sum(x["returned"] for x in release_rows if prev<=x["ts_ns"]<=t)
                    transitions["after_release"]+=int(returned>0)
                    transitions["sufficient_release"]+=int(returned>=need)
                    stalls.append((t-prev)/1e6)
        if kind!="tick" or t<=start or e["begin"]>=end or e["why"]!="allocation":
            continue
        rid,mode,required,free,wm,res=e["denial"]
        deficit=required+res-free
        last_fail[rid]=(t,deficit)
        dt=(min(t,end)-max(start,e["begin"]))/NS
        times["denied"]+=dt
        if e["exclusive"]!=e["pinned"] or sum(map(len,live.values()))!=e["pinned"]:
            times["shared_or_changed"]+=dt
            continue
        counts=Counter()
        for key,ids in live.items():
            pair=sends[key]
            if len(pair)!=2:
                stage="unmatched"
            elif t<min(x["d2h_start"] for x in pair):
                stage="pre_staging"
            elif t<min(x["send_start"] for x in pair):
                stage="staging"
            elif t<max(x["ts_ns"] for x in pair):
                stage="sending"
            else:
                stage="post_send"
            counts[stage]+=len(ids)
        for k,v in counts.items():
            phases[k]+=v*dt
        for k in ("pre_staging","staging","sending","post_send","unmatched"):
            if counts[k]>=deficit:
                times[k+"_alone"]+=dt
        if counts["sending"]+counts["post_send"]>=deficit:
            times["send_or_later"]+=dt
        if sum(counts.values())-counts["unmatched"]>=deficit:
            times["matched_only"]+=dt
    result=dict(seconds=times,block_seconds=phases,transitions=transitions,
                last_reject_to_admit_ms=stats(stalls))
    (root/"phase.json").write_text(json.dumps(result,indent=2)+"\n")
    print(root.name,result)


if __name__=="__main__":
    for arm in "AB":
        analyze(HERE/arm)
