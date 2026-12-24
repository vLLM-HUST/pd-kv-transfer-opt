"""Separate the last response header path and compare local copy with decode."""
from analyze import load, rows, write
from pathlib import Path
from collections import defaultdict
from statistics import mean
import sys


def summarize(c, events, a, plans):
    z, = [x["window_start"] for x in c if x.get("arm")==a and "window_start" in x]
    calls = {v["id"]: v for v in c if v.get("id") in plans and v["start"]>=z}
    ids = {v[k]:i for i,v in calls.items() for k in ["d_id","p_id"]}
    group = defaultdict(dict)
    steps = defaultdict(list)
    batches = defaultdict(list)
    for e in events:
        k = e["event"]
        i = ids.get(e.get("request","").split("-0-")[0])
        if i and k in ("restored","queued","received","sent"):
            group[i,e["rank"]][k] = e
        if k=="sample_step" and e["instance"].startswith("D") and any(j in calls for j in e["requests"]):
            batches[e["instance"]].append((e["step_ns"],len(e["requests"])))
            for j in e["requests"]:
                steps[j].append(e["step_ns"])
    prev = {}
    recv = defaultdict(list)
    for (i,k), g in sorted(group.items(), key=lambda t:t[1]["restored"]["get_start"]):
        role = calls[i]["decode"]
        g["prior"] = prev.get((role,k),0)
        prev[role,k] = g["received"]["ts_ns"]
        recv[role].append((g["received"]["received"],g["received"]["ts_ns"]))
    records = []
    for i,v in calls.items():
        d = v["decode"]
        pair = [group[i,k] for k in (0,1)]
        q = min(g["queued"]["ts_ns"] for g in pair)
        g = max(pair,key=lambda x:x["received"]["first"])
        e = g["received"]
        s = g["sent"]
        begin = g["restored"]["get_start"]
        q2 = g["queued"]["ts_ns"]
        prior = max(q2, g["prior"])
        assert q <= q2 <= prior <= begin <= e["start"] <= e["first"]
        done = max(u["received"]["ts_ns"] for u in pair)
        got = max(u["received"]["received"] for u in pair)
        records.append(dict(id=i, skew=(q2-q)/1e6, previous=(prior-q2)/1e6,
                            dispatch=(begin-prior)/1e6, local=(e["start"]-begin)/1e6,
                            header=(e["first"]-e["start"])/1e6,
                            d2h=(s["d2h_end"]-s["d2h_start"])/1e6,
                            pre=(e["first"]-q)/1e6, tcp=(got-e["first"])/1e6,
                            post=(done-got)/1e6,
                            ready=done, last=max(steps[i]), first=min(steps[i])))
    # Only compare adjacent steps <=200 ms apart. Use step timestamps, not GPU busy time.
    ready = defaultdict(list)
    for r in records:
        ready[calls[r["id"]]["decode"]].append((r["ready"],r["last"]))
    samples = []
    for d, seq in batches.items():
        for (start,b0),(end,b1) in zip(seq,seq[1:]):
            nready = sum(lo<=end<=hi for lo,hi in ready[d])
            samples.append((b0,b1,nready,(end-start)/1e6,
                            any(lo<=start and end<=hi for lo,hi in recv[d]),
                            any(lo<end and start<hi for lo,hi in recv[d])))
    row = {"arm":a}
    for k in ["skew","previous","dispatch","local","header","d2h","pre","tcp","post"]:
        row[k+"_ms"] = mean(r[k] for r in records)
    for inside in [True,False]:
        vals = [gap for b0,b1,n,gap,full,partial in samples
                if b0==b1==1 and 0<gap<=200 and (full if inside else not partial)]
        k = "during" if inside else "outside"
        row[k+"_gaps"] = len(vals)
        row[k+"_ms"] = mean(vals) if vals else None
    row["multi_steps"] = sum(b1>1 for _,b1,*_ in samples)
    row["ready2"] = sum(n>1 for _,_,n,*_ in samples)
    row["max_ready"] = max(n for _,_,n,*_ in samples)
    return row


if __name__=="__main__":
    root, out = map(Path,sys.argv[1:3])
    c, events = load(root)
    write(out/"critical.csv",[summarize(c,events,a,{v["id"] for v in rows(root/(a+".csv"))})
                              for a in sys.argv[3]])
