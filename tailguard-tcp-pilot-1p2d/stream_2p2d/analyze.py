"""Recompute the 2P2D study from client, rank and scheduler receipts (stdlib)."""
from collections import Counter, defaultdict
import csv
import gzip
import hashlib
import json
from pathlib import Path
from statistics import mean, median
import sys

NS = 10**9


def read(path):
    with gzip.open(path, "rt") as f:
        yield from map(json.loads, f)


def rows(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def write(path, data):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=data[0], lineterminator="\n")
        w.writeheader()
        w.writerows(data)


def area(intervals):
    t = total = 0
    for lo, hi in sorted(intervals):
        assert lo <= hi
        total += max(0, hi - max(lo, t))
        t = max(t, hi)
    return total / NS


def payload(e):
    return sum(e[k] for k in ("attention", "conv", "recurrent"))


def load(root):
    for role in "PD":
        for line in (root / (role + ".sha256")).read_text().splitlines():
            h, f = line.split()
            assert h == hashlib.sha256((root / f).read_bytes()).hexdigest(), f
    events = sorted((e for p in root.glob("events-*.jsonl.gz") for e in read(p)),
                    key=lambda e: e["ts_ns"])
    return list(read(root / "client.jsonl.gz")), events


def analyze(root, c, events, a):
    z, = [e["window_start"] for e in c if e.get("arm") == a and "window_start" in e]
    plans = {x["id"]: x for x in rows(root / (a + ".csv"))}
    all_calls = {x["id"]: x for x in c if x.get("id") in plans}
    assert all_calls.keys() == plans.keys()
    calls = {i: v for i, v in all_calls.items() if v["start"] >= z}
    assert len(calls) == {"H": 200, "L": 200, "B": 200, "R": 200, "U": 200, "C": 10}.get(a, 20)
    lanes = defaultdict(int)
    for i, v in all_calls.items():
        p = plans[i]
        assert v["state"] == "done" and v["digest"] == p["sent"] and v["target_sha"] == p["target"]
        assert len(v["tokens"]) == int(p["output"]) and p["decode"] == v["decode"]
        assert bool(int(p["turn"])) == (i in calls)
        if int(p["turn"]) > 1:
            sid, turn = i.rsplit("-", 1)
            dt = (v["start"] - calls[sid + "-" + str(int(turn)-1)]["end"]) / NS
            assert -0.005 < dt - float(p["gap"]) < 1
        if i in calls:
            lanes[p["lane"]] = max(lanes[p["lane"]], v["end"])
    for role in "PD":
        fb = [e for e in read(root / ("feedback-" + role + ".jsonl.gz")) if e["request_id"] in plans]
        assert {(e["request_id"], e["rank"]) for e in fb} == {(i, k) for i in plans for k in (0, 1)}
        assert all(e["all_consumed_tokens_match"] and not e["input_token_mismatches"] for e in fb)
    ids = {e[k]: i for i, e in all_calls.items() for k in ("p_id", "d_id")}

    def key(rid):
        return ids.get(rid.split("-0-")[0])

    rank = defaultdict(dict)
    steps = defaultdict(list)
    sched = defaultdict(list)
    p_wait = {}
    batches = []
    for e in events:
        typ = e["event"]
        i = key(e.get("request", ""))
        if typ in ("sent", "received", "queued", "restored") and i:
            group = rank[i, e["rank"]]
            assert typ not in group
            group[typ] = e
        if typ == "sample_step" and e["instance"].startswith("D"):
            members = [j for j in e["requests"] if j in calls]
            if members:
                assert len(members) == len(e["requests"])
                batches.append((e["instance"], e["step_ns"], len(members)))
                for j in members:
                    steps[j].append(e["step_ns"])
        if typ == "schedule":
            for rid in e["waiting"]:
                if e["instance"].startswith("P") and key(rid) in calls:
                    p_wait.setdefault(key(rid), e["ts_ns"])
            for rid, n in e["scheduled"].items():
                if key(rid) in calls:
                    sched[key(rid), e["instance"][0]].append((e["ts_ns"], n))
    assert len(rank) == 2 * len(plans)
    ranks = []
    detail = []
    prev = {}
    for (i, k), g in sorted(rank.items(), key=lambda item: item[1]["restored"]["get_start"]):
        s, q, u, r = (g[t] for t in ("sent", "queued", "restored", "received"))
        assert s["rate"] == int(a in "LBR" and i in calls)
        assert all(s[t] == r[t] for t in ("attention", "conv", "recurrent"))
        if "variant" in s:
            assert s["variant"] == r["variant"] == {"X":"original","C":"check","T":"d_only"}.get(a,"stream")
            if a == "C":
                assert s["checked"] and r["checked"]
        if i not in calls:
            continue
        d = calls[i]["decode"]
        queued, start, get = q["ts_ns"], r["start"], u["get_start"]
        prev_end = prev.get((d, k), 0)
        assert prev_end <= get
        prev[d, k] = r["ts_ns"]
        overlap = max(0, prev_end - queued)
        assert queued <= get <= start <= r["first"] <= r["received"] <= r["ts_ns"]
        ranks.append(dict(id=i, rank=k, decode=d, bytes=payload(s),
                          queue_ms=(get-queued)/1e6, prior_ms=overlap/1e6,
                          local_ms=(start-get)/1e6, header_ms=(r["first"]-start)/1e6,
                          d2h_ms=(s["d2h_end"]-s["d2h_start"])/1e6,
                          tcp_ms=(r["received"]-r["first"])/1e6,
                          post_ms=(r["ts_ns"]-r["received"])/1e6,
                          submit_ms=(r["submitted"]-r["copy_begin"])/1e6 if "submitted" in r else None,
                          fence_ms=(r["synced"]-r["submitted"])/1e6 if "submitted" in r else None,
                          pieces=r.get("pieces"), checked=int(r.get("checked", False))))
    rx = defaultdict(list)
    waiting = defaultdict(list)
    ready = defaultdict(list)
    for i, v in calls.items():
        d = v["decode"]
        pair = [rank[i, k] for k in (0, 1)]
        rec = [g["received"] for g in pair]
        q = min(g["queued"]["ts_ns"] for g in pair)
        hdr = max(r["first"] for r in rec)
        land = max(r["received"] for r in rec)
        done = max(r["ts_ns"] for r in rec)
        assert len(steps[i]) == len(v["tokens"]) and min(steps[i]) >= done
        waiting[d].append((q, done))
        ready[d].append((done, max(steps[i])))
        rx[d].extend((r["first"], r["received"]) for r in rec)
        p0 = min(t for t, n in sched[i, "P"])
        detail.append(dict(id=i, decode=d, tokens=len(steps[i]), bytes=sum(map(payload, rec)),
                           p_actual=sum(n for t, n in sched[i, "P"]),
                           d_hbm=min(g["queued"]["hbm_tokens"] for g in pair),
                           d_local_blocks=sum(g["restored"]["hits"] for g in pair),
                           p_wait_ms=max(0, p0-p_wait.get(i, p0))/1e6,
                           p_ms=(v["p_end"]-v["start"])/1e6,
                           pre_ms=(hdr-q)/1e6, receive_ms=(land-hdr)/1e6, h2d_ms=(done-land)/1e6,
                           handoff_ms=(done-q)/1e6,
                           ttft_ms=(v["tokens"][0]-v["start"])/1e6,
                           ready_to_step_ms=(min(steps[i])-done)/1e6,
                           start=(v["start"]-z)/NS, end=(v["end"]-z)/NS))
    total = sum(v["tokens"] for v in detail)
    b = sum(v["bytes"] for v in detail)
    t = (max(lanes.values())-z)/NS
    active = area(rx["D0"]+rx["D1"])
    h = dict(arm=a, done=len(detail), tokens=total, seconds=t, tps=total/t, bytes=b,
             active=active, gbps=b*8/NS/active, demand=b*8/NS/t,
             p_actual=sum(v["p_actual"] for v in detail),
             d_hbm=sum(v["d_hbm"] for v in detail), batch=total/len(batches),
             max_batch=max(n for _, _, n in batches), first_exit=(min(lanes.values())-z)/NS,
             inflight=sum(v["end"]-v["start"] for v in detail)/t)
    for k in ("pre_ms", "receive_ms", "h2d_ms", "handoff_ms", "ttft_ms", "ready_to_step_ms",
              "p_ms", "p_wait_ms"):
        h[k] = mean(v[k] for v in detail)
    for k in ("queue_ms", "prior_ms", "local_ms", "header_ms", "d2h_ms", "tcp_ms",
              "post_ms", "submit_ms", "fence_ms", "pieces"):
        if ranks[0][k] is not None:
            h["rank_"+k] = mean(v[k] for v in ranks)
    for d in ("D0", "D1"):
        h[d+"_rx_empty_s"] = area(rx[d]+ready[d])-area(ready[d])
        h[d+"_await_empty_s"] = area(waiting[d]+ready[d])-area(ready[d])
        h[d+"_ready"] = sum(b-a for a,b in ready[d])/NS/t
        h[d+"_waiting"] = sum(b-a for a,b in waiting[d])/NS/t
    print(a, total, round(t, 3), round(total/t, 3), "token/s", flush=True)
    return h, detail, ranks, calls, z


def main(root, out, arms):
    if not __debug__:
        raise RuntimeError("Use Python without -O")
    out.mkdir(parents=True, exist_ok=True)
    c, events = load(root)
    if (root / "L.csv").exists() and (root / "B.csv").exists():
        # The first L attempt was mixed-rate and is never a comparison arm.
        if "L" in arms:
            raise ValueError("L is the excluded mixed-rate attempt in this run. Use B and R.")
        bad = {v["p_id"] for v in c if v.get("id", "").startswith("L-")
               and v["start"] >= next(r["window_start"] for r in c
                                     if r.get("arm") == "L" and "window_start" in r)}
        counts = Counter(e["rate"] for e in events if e["event"] == "sent" and
                         e["request"].split("-0-")[0] in bad)
        print("EXCLUDED mixed L, formal rank counts", counts)
    data = {a:analyze(root, c, events, a) for a in arms}
    for pair in ("HL", "HB", "UR"):
        if not all(a in arms for a in pair):
            continue
        hi = min(data[a][0]["first_exit"] for a in pair)
        for a in pair:
            h, detail, _, calls, z = data[a]
            h["common_hi"] = hi
            h["common_tps"] = sum(5 <= (t-z)/NS < hi for v in calls.values()
                                  for t in v["tokens"])/(hi-5)
        x, y = [{v["id"][2:]:v for v in data[a][1]} for a in pair]
        assert x.keys() == y.keys()
        for k in ("bytes", "p_actual", "d_hbm", "tokens", "decode"):
            print("differences", k, sum(x[i][k] != y[i][k] for i in x))
        print("whole-round change", data[pair[1]][0]["tps"]/data[pair[0]][0]["tps"]-1)
        plans = [{v["id"][2:]:v for v in rows(root/(a+".csv"))} for a in pair]
        for i, v in plans[0].items():
            for k in ("lane", "turn", "decode", "input", "output", "gap", "original", "target"):
                assert v[k] == plans[1][i][k]
    write(out/"requests.csv", [v for a in arms for v in data[a][1]])
    write(out/"shards.csv", [v for a in arms for v in data[a][2]])
    (out/"summary.json").write_bytes((json.dumps([data[a][0] for a in arms], indent=2)+"\n").encode())


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3])
