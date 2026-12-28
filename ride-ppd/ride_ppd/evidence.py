"""Per-request conservation and timing checks; no framework dependencies."""
from collections import defaultdict
import gzip
import json
import math
from pathlib import Path
from statistics import mean

from .common import BYTES, CFG


def pack(directory, rows, events, meta):
    root = Path(directory)
    for f, data in (("requests", rows), ("events", events)):
        with gzip.open(root/(f+".jsonl.gz"), "wt", compresslevel=4) as out:
            for x in data:
                out.write(json.dumps(x, separators=(",", ":"), allow_nan=False)+"\n")
    (root/"case.json").write_text(json.dumps(meta, indent=2, allow_nan=False)+"\n")


def read(directory):
    p = Path(directory)
    def get(f):
        with gzip.open(p/(f+".jsonl.gz"), "rt") as fd:
            return [json.loads(line) for line in fd]
    return get("requests"), get("events"), json.loads((p/"case.json").read_bytes())


def union(intervals):
    end = span = 0
    for a, b in sorted(intervals):
        assert 0 < a <= b
        span += max(0, b-max(end, a))
        end = max(end, b)
    return span


def quantile(x, q):
    if not x:
        return None
    xs = sorted(x)
    j = (len(xs)-1)*q
    k = int(j)
    return xs[k]+(j-k)*(xs[math.ceil(j)]-xs[k])


def metrics(rows):
    if not rows:
        return dict(count=0)
    tt = [(r["first"]-r["begin"])/1e6 for r in rows]
    tp = [(r["end"]-r["first"])/1e6/(r["out"]-1) for r in rows if r["out"]>1]
    lat = [(r["end"]-r["begin"])/1e6 for r in rows]
    return dict(count=len(rows), avg_ttft_ms=mean(tt), avg_tpot_ms=mean(tp) if tp else 0.,
                avg_e2e_ms=mean(lat), p99_ttft_ms=quantile(tt, .99), p99_tpot_ms=quantile(tp, .99),
                p99_e2e_ms=quantile(lat, .99), p99_worst_gap_ms=quantile([r["gap"]/1e6 for r in rows], .99))


def audit(rows, events, meta):
    groups = defaultdict(lambda: defaultdict(list))
    transport=meta["status"].get("transport","full")
    assert transport=="full" or transport=="resident_suffix" and meta["mode"]=="pd"
    [epoch]=[e for e in events if e["event"]=="begin"]
    assert epoch.get("transport","full")==transport
    for e in events:
        assert e["event"] not in ("wire_error", "error")
        if e["event"] != "begin":
            groups[e["rid"]][e["event"]].append(e)
    assert len(groups) == len(rows) == meta["status"]["requests"] and len(rows)
    assert not meta["status"]["inflight"] and not meta["status"]["errors"]
    prev, last_p, facts, wire = {}, {}, [], []
    for r in sorted(rows, key=lambda a:(a["session"],a["turn"])):
        rid = r["id"]
        z = groups.pop(rid)
        def single(key):
            [v] = z[key]
            return v
        a = single("route")
        n, y, k, i = r["n"], r["out"], r["turn"], r["session"]
        assert r["ok"] and not r["expired"] and r["target"] == y == a["target"] and y > 0
        assert r["turn"] == a["turn"] and a["ctx"] == r["hist"] and n == r["hist"]+r["add"]
        assert a["added"] == r["add"]
        assert r["begin"] <= a["received"] <= a["decision"] <= a["decided"] <= a["ns"]
        assert a["ns"] <= single("dto")["ns"] <= single("dfirst")["ns"] <= r["first"] <= r["last"] <= r["end"]
        assert r["end"] >= single("dend")["ns"]-100_000_000
        if k == 1:
            assert i not in prev and r["hist"] == 0 and not a["local"]
            assert r["begin"] >= r["planned"]-1_000_000
        else:
            old, lane = prev[i]
            assert old["joined"] == r["prefix"] and old["end"] <= r["begin"]
            assert old["n"]+old["out"] == r["hist"] and old["turn"]+1 == k and lane == a["lane"]
        prev[i] = (r, a["lane"])
        local = a["local"]
        if meta["mode"] in ("pd", "static"):
            assert local == (meta["mode"] == "static" and k > 1)
        instances = ["D"] if local else ["P", "D"]
        assert {e["inst"] for e in z["finish"]} == {s+str(a["lane"]) for s in instances}
        assert len(z["finish"]) == len(instances)
        f = dict(lane=a["lane"], local=local, rule=a["rule"], qps=a["qps"],
                 decision_us=(a["decided"]-a["decision"])/1e3)
        for side in instances:
            name = side+str(a["lane"])
            [fin] = [e for e in z["finish"] if e["inst"] == name]
            assert fin["preemptions"] == 0 and fin["outputs"] == (1 if side=="P" else y)
            steps = [e for e in z["step"] if e["inst"]==name]
            apc, ext = steps[0]["apc"], steps[0]["ext"]
            assert apc % CFG["block_size"] == 0 and apc >= 0
            start = apc+ext
            for j, e in enumerate(steps):
                assert e["start"] == start and e["take"] > 0 and n == e["n"]
                assert e["last"] == (j == len(steps)-1) and e["ns"] <= fin["ns"]
                start += e["take"]
            assert start == n and n > apc+ext
            f[side+"_apc"] = apc
            f[side+"_work"] = n-apc-ext
            if side == "P":
                assert apc <= last_p.get(i, 0) and ext == 0
                last_p[i] = n
            else:
                assert apc <= max(0,r["hist"]-1)
                assert ext == (0 if local else n-1-apc)
                f["D_ext"] = ext
                f["potential"] = (max(0,r["hist"]-1)//CFG["block_size"])*CFG["block_size"]
        if local:
            assert not any(z[what] for what in ("stage","send","load","recv","pdone"))
            f["size"] = 0
        else:
            b, s, d, l = [single(what) for what in ("stage","send","recv","load")]
            assert b["inst"] == s["inst"] == "P"+str(a["lane"])
            assert d["inst"] == l["inst"] == "D"+str(a["lane"])
            if transport=="resident_suffix":
                assert f["potential"]==f["D_apc"]
                assert b["wire_start"]==f["D_apc"] and b["wire_end"]==n-1
                wire_tokens=f["D_ext"]
            else:
                assert b.get("wire_start",0)==0 and b.get("wire_end",n)==n
                wire_tokens=n
            assert wire_tokens*BYTES == s["size"] == b["size"] == d["size"]
            assert b["ns"] <= single("pdone")["ns"] <= d["queued"] <= d["begin"] <= d["end"]
            assert d["end"] <= single("dto")["ns"] <= l["begin"]
            assert l["start"] == f["D_apc"] and l["end"] == n-1 and l["copied"] == f["D_ext"]
            assert s["rate"] == int(CFG["gbps"]*1e9)
            assert s["ns"] >= s["due"] and s["begin"] <= s["first"]
            wire.append((s["begin"], s["ns"]))
            f.update(size=s["size"], stage_ms=(b["ns"]-b["begin"])/1e6,
                     load_ms=(l["ns"]-l["begin"])/1e6,
                     queue_ms=(d["begin"]-d["queued"])/1e6, rx_ms=(d["end"]-d["begin"])/1e6)
        facts.append({**r, **f})
    assert not groups and len(prev) == meta["sessions"]
    secs = (max(x["end"] for x in rows)-min(x["planned"] for x in rows if x["turn"]==1))/1e9
    span = union(wire)
    size = sum(x["size"] for x in facts)
    active = size*8/span if span else 0.
    assert active <= CFG["gbps"]*1.002, active
    t1 = [x for x in facts if x["turn"] == 1]
    t2 = [x for x in facts if x["turn"] > 1]
    total = sum(x["out"] for x in rows)
    late = sum(x["end"]-x["begin"] > meta["slo"]*1e9 for x in rows)
    profile = dict(config={"pd":"2P_2D","static":"2P_2pD"}.get(meta["mode"], meta["mode"]),
                   workload=meta["workload"], qps=meta["qps"],
                   turn1=metrics(t1), turn2=metrics(t2), average=metrics(rows),
                   duration_sec=secs, output=total, throughput=dict(tokens_per_sec=total/secs,
                   requests_per_sec=len(rows)/secs), success_rate=1-late/len(rows),
                   completed=len(rows), late=late, size=size, active_Gbps=active,
                   active_sec=span/1e9, local=sum(x["local"] for x in t2),
                   p99_release_ms=quantile([(x["begin"]-x["planned"])/1e6 for x in t1],.99))
    return profile, facts
