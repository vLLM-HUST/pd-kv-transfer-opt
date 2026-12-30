"""Independently audit numerical paths and single-D interference records."""
import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path
from statistics import mean, median

from ride_ppd.common import BYTES, CFG
from ride_ppd.evidence import read, metrics


def probe(d, transport="full"):
    directory = Path(d)
    record = json.loads((directory/"probe.json").read_bytes())
    with gzip.open(directory/"events.jsonl.gz", "rt") as log:
        events = [json.loads(line) for line in log]
    rows = record["pairs"]
    st = record["status"]
    assert st.get("transport","full")==transport
    [epoch]=[e for e in events if e["event"]=="begin"]
    assert epoch.get("transport","full")==transport
    assert st["requests"] == len(rows)*2 and st["errors"] == st["inflight"] == 0
    assert not any(e["event"] in ("error","wire_error") for e in events)
    by_id = defaultdict(list)
    for e in events:
        by_id[e["rid"]].append(e)
    last_p, prev = {}, {}
    detail = []
    block = CFG["block_size"]
    for pair in rows:
        r, ref = pair["path"], pair["ref"]
        assert r["ok"] and ref["ok"] and r["prompt"] == ref["prompt"]
        assert r["n"] == ref["n"] and r["out"] == ref["out"] == r["target"]
        assert (r["answer"] == ref["answer"]) == (pair["equal_prefix"] == r["out"])
        sid, _ = r["id"].rsplit("-",1)
        if r["turn"] > 1:
            assert prev[sid]["joined"] == r["prefix"] and prev[sid]["end"] <= r["begin"]
        prev[sid] = r
        results = dict(id=r["id"], n=r["n"], history=r["hist"], added=r["add"],
                       local=pair["local"], equal=pair["equal_prefix"], target=r["out"])
        for tested, local, cold in [(r,pair["local"],False), (ref,True,True)]:
            rid, n = tested["id"], tested["n"]
            ev = by_id[rid]
            def of(key):
                return [e for e in ev if e["event"] == key]
            [a] = of("route")
            assert a["local"] == local and a["ctx"] == tested["hist"]
            lane = str(a["lane"])
            assert len(of("finish")) == (1 if local else 2)
            for side in ("D",) if local else ("P","D"):
                name = side+lane
                [finish] = [e for e in of("finish") if e["inst"] == name]
                assert finish["preemptions"] == 0
                assert finish["outputs"] == (tested["out"] if side == "D" else 1)
                steps = [e for e in of("step") if e["inst"] == name]
                apc, ext = steps[0]["apc"], steps[0]["ext"]
                potential = max(0,tested["hist"]-1) if side=="D" else last_p.get(sid,0)
                assert apc == potential//block*block, (rid,side,apc,potential)
                assert ext == (n-1-apc if side=="D" and not local else 0)
                start = apc+ext
                for j, e in enumerate(steps):
                    assert e["start"] == start and e["take"] > 0 and e["last"] == (j==len(steps)-1)
                    start += e["take"]
                assert start == n
                if side=="P":
                    last_p[sid] = n
                if cold:
                    assert apc == ext == 0
                else:
                    results[side+"_apc"] = apc
                    results[side+"_work"] = n-apc-ext
                    results[side+"_chunks"] = len(steps)
            if local:
                for k in ("send","recv","stage","load"):
                    assert not of(k)
            else:
                [tx], [rx], [ld], [stage] = map(of, ("send","recv","load","stage"))
                assert tx["sha"] == rx["sha"] and len(tx["sha"]) == len(ld["checked"]) == 64
                if transport=="resident_suffix":
                    assert stage["wire_start"]==results["D_apc"] and stage["wire_end"]==n-1
                    assert tx["sha"]==ld["checked"]
                    size=BYTES*(n-1-results["D_apc"])
                else:
                    size=BYTES*n
                assert tx["size"] == rx["size"] == stage["size"] == size
                assert ld["start"] == results["D_apc"] and ld["end"] == n-1
                assert ld["copied"] == n-1-results["D_apc"]
                results.update(wire_bytes=tx["size"], readback_bytes=ld["copied"]*BYTES)
        detail.append(results)
    return detail


def single(d):
    r, events, case = read(d)
    n, kind = case["n"], case["case"]
    warm, background, extra = r[0], r[1:n+1], r[n+1:]
    assert len(background) == n
    assert len(extra) == (case["count"] if kind != "base" else 0)
    assert warm["n"]==2048 and warm["out"]==1 and warm["end"] <= min(x["begin"] for x in background)
    if case["arrival"] == "overlap":
        assert max(row["times"][5] for row in background) <= case["launch"]
    assert all(e["event"] not in ("load","recv","stage","send","error","wire_error") for e in events)
    prefill = defaultdict(list)
    end = {}
    for e in events:
        if e["event"] == "step":
            assert e["inst"]=="D0" and e["ext"]==0
            prefill[e["rid"]].append(e)
        if e["event"] == "finish":
            assert e["rid"] not in end and e["preemptions"]==0
            end[e["rid"]] = e["outputs"]
    assert end == {x["id"]: x["target"] for x in r}
    overlap, amounts = [], []
    for j,x in enumerate(r):
        ts=x["times"]
        assert x["ok"] and len(ts)==x["out"] and x["first"]==ts[0]<=ts[-1]==x["last"]
        assert ts == sorted(ts) and x["gap"] == max((b-a for a,b in zip(ts,ts[1:])),default=0)
        if j:
            assert x["out"] == 64
        added=j>n
        expect = 2048 if (added and kind=="append") or 0<j<=n else 0
        steps = prefill[x["id"]]
        assert steps[0]["apc"]==expect
        work=sum(e["take"] for e in steps)
        assert work==x["n"]-expect
        if added:
            assert work == (3072 if kind=="equal_total" else 1024)
            overlap.extend(e["dec"] for e in steps)
            amounts.extend(e["take"] for e in steps)
        elif j:
            assert work==4
    p=metrics(background)
    expected=json.loads((Path(d)/"summary.json").read_bytes())
    assert p==expected["decode"]
    return dict(arm=case["arm"],n=n,repeat=case["repeat"],kind=kind,count=case["count"],
                arrival=case["arrival"], overlap=overlap,work=amounts,
                tpot=p["avg_tpot_ms"],ttft=p["avg_ttft_ms"],
                worst=mean(x["gap"] for x in background)/1e6,
                in_batch=sum(e["take"]*e["dec"] for x in extra for e in prefill[x["id"]]),
                out=sum(x["out"] for x in background),
                makespan=(max(x["end"] for x in background)-min(x["begin"] for x in background))/1e9)


def summarize_micro(samples):
    buckets=defaultdict(dict)
    for r in samples:
        key=(r["arrival"],r["count"],r["n"],r["repeat"])
        assert r["kind"] not in buckets[key]
        buckets[key][r["kind"]]=r
    groups=defaultdict(list)
    for key,t in sorted(buckets.items()):
        arrival,count,n,repeat=key
        assert {"base","full","append"}<=set(t)
        for kind,x in t.items():
            for metric in ("tpot","worst","ttft"):
                x[metric+"_pct"] = 100*(x[metric]/t["base"][metric]-1)
            x["append_minus_full_ms"]=t["append"]["tpot"]-t["full"]["tpot"]
            groups[arrival,count,n,kind].append(x)
    out=[]
    for (arrival,count,n,kind), rows in sorted(groups.items()):
        ov=[d for x in rows for d in x["overlap"]]
        t=dict(arrival=arrival,count=count,n=n,kind=kind,repeats=len(rows),
               min_decode=min(ov,default=None),max_decode=max(ov,default=None))
        for k in ("tpot","tpot_pct","worst","worst_pct","ttft","append_minus_full_ms"):
            t[k]=median(x[k] for x in rows)
        t["min_pct"]=min(x["tpot_pct"] for x in rows)
        t["max_pct"]=max(x["tpot_pct"] for x in rows)
        out.append(t)
    return out


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("out",type=Path)
    ap.add_argument("groups",nargs="+")
    a=ap.parse_args()
    ms=[]
    for pattern in a.groups:
        for path in sorted(a.out.glob(pattern)):
            if (path/"probe.json").exists():
                pairs=probe(path)
                print(path.name, len(pairs), sum(x["equal"] for x in pairs),
                      sum(x["target"] for x in pairs), sum(x.get("readback_bytes",0) for x in pairs))
            elif (path/"done").exists():
                ms.append(single(path))
    for item in summarize_micro(ms):
        print(item["arrival"],item["n"],item["kind"],round(item["tpot"],3),
              round(item["tpot_pct"],2),round(item["worst"],1),item["min_decode"],item["max_decode"])
