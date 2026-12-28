"""Run a short paired test, the paper grid or a paired held-out comparison."""
import argparse
import asyncio
from array import array
import gzip
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from urllib.request import urlopen

from ride_ppd.client import session, start, status, submit, URL
from ride_ppd.common import CFG, ROOT, endpoint, now
from ride_ppd.evidence import pack, audit, read
from ride_ppd.workload import synthetic, share, plan


def logs():
    return {f: f.stat().st_size for f in (ROOT/"logs").glob("*.jsonl")}


def gather(offsets, arm):
    rows = []
    for path in logs():
        with path.open("rb") as f:
            f.seek(offsets.get(path, 0))
            for line in f:
                e = json.loads(line)
                if e["rid"].startswith(arm+"-") or e["rid"] == arm:
                    rows.append(e)
    return sorted(rows, key=lambda r:r["ns"])


async def run(cli, arm, case, seq, slo):
    d = ROOT/"out"/arm
    d.mkdir(parents=True)
    retry=ROOT/"rejected"/(arm+".stream.json")
    epoch=""
    if retry.exists():
        original=json.loads(retry.read_bytes())
        assert original["arm"]==arm and not original["accepted"]
        epoch=hashlib.sha256(retry.read_bytes()).hexdigest()
        case=dict(case,cache_restart=epoch)
    rows, stamps = [], {}
    offsets = logs()
    origin = await start(cli, arm, case["mode"])
    async def play(i, item):
        at, sid, turns = item
        planned = origin + round(at*1e9)
        await asyncio.sleep(max(0., (planned-now())/1e9))
        history = []
        for k, (delta, y) in enumerate(turns,1):
            rid = f"{arm}-{i}-{k}"
            seed = (case["seed"]+1009*i+k) % (2**31)
            r, tokens, times, _ = await submit(cli, arm, rid, sid, k, history, delta, y, seed,
                                              timeout=1800, planned=planned if k==1 else None,
                                              salt=hashlib.sha256((epoch+arm+sid).encode()).hexdigest()
                                              if epoch else None)
            r["session"] = i
            rows.append(r)
            stamps[rid] = array("Q",times)
            if not r["ok"]:
                raise RuntimeError(f"watchdog or lost request {rid}")
            history.extend(delta)
            history.extend(tokens)
    results = await asyncio.gather(*(play(i,s) for i,s in enumerate(seq)),return_exceptions=True)
    for _ in range(100):
        s = await status(cli)
        if s["inflight"] == 0:
            break
        await asyncio.sleep(.05)
    meta = dict(case, arm=arm, slo=slo, origin=origin, sessions=len(seq), status=s,
                planned_requests=sum(len(turns) for _,_,turns in seq))
    ev = gather(offsets, arm)
    pack(d, rows, ev, meta)
    # Failed attempts can supply missing keys only, never timings or scores.
    errors=[e for e in ev if e["event"]=="error"]
    bad=sum(isinstance(r,Exception) for r in results)
    if (bad and case["mode"]=="dynamic" and bad==len(errors)==s["errors"]
            and not s["inflight"] and all(e["reason"]=="MissingCell" for e in errors)):
        directory=ROOT/"rejected"
        directory.mkdir(exist_ok=True)
        failed=dict(arm=arm,accepted=False,completed=len(rows),planned=meta["planned_requests"],
                    missing=[dict(request=e["rid"],key=e["key"]) for e in errors])
        (directory/(arm+".json")).write_text(json.dumps(failed,indent=2)+"\n")
        raise RuntimeError(f"Rejected {arm}: profile missing cells, then retry in a new namespace")
    # Numeric arrival timestamps only. No prompts or generated text.
    with gzip.open(d/"times.u64.gz", "wb", compresslevel=1) as f:
        for r in rows:
            f.write(stamps[r["id"]].tobytes())
    for result in results:
        if isinstance(result, Exception):
            raise result
    assert len(rows) == meta["planned_requests"]
    return audit(rows, ev, meta)[0]


def complete(d, p):
    (d/"summary.json").write_text(json.dumps(p, indent=2)+"\n")
    (d/"done").write_text("ok\n")
    print(time.strftime("%H:%M:%S",time.gmtime()),d.name,p["config"],p["workload"],p["qps"],
          p["completed"],f'{p["duration_sec"]:.2f}s {p["throughput"]["tokens_per_sec"]:.2f}t/s',
          f'T2 {p["turn2"]["avg_ttft_ms"]:.2f}/{p["turn2"]["avg_tpot_ms"]:.2f}ms',
          f'net {p["active_Gbps"]:.5f} releaseP99 {p["p99_release_ms"]:.3f}ms late {p["late"]}',flush=True)


async def main(a):
    if a.command == "grid":
        entries = plan(a.seed)
        out = ROOT/"plans"/(a.prefix+".json")
        out.parent.mkdir(exist_ok=True)
        raw = json.dumps(entries,indent=2)+"\n"
        if out.exists():
            assert out.read_text()==raw
        else:
            out.write_text(raw)
    elif a.command == "share":
        entries = [dict(workload="share", seed=a.seed, qps=q, mode=mode, offset=a.offset, count=a.count)
                   for j,q in enumerate(a.rates) for mode in a.modes[j%len(a.modes):]+a.modes[:j%len(a.modes)]]
    else:
        entries = [dict(workload=a.workload, qps=a.qps, seed=a.seed, mode=mode) for mode in a.modes]
    async with session() as cli:
        for i, case in enumerate(entries):
            if i < a.lower or i >= a.upper:
                continue
            if (ROOT/"pause").exists():
                print("Paused before",i)
                break
            arm = f"{a.prefix}{i:03d}"
            if a.attempt:
                assert case["mode"]=="dynamic" and a.attempt>0
                for old in range(a.attempt):
                    prior=arm+("a"+str(old) if old else "")
                    assert (ROOT/"rejected"/(prior+".json")).is_file()
                    assert not (ROOT/"out"/prior/"done").exists()
                arm+="a"+str(a.attempt)
            d = ROOT/"out"/arm
            if (d/"done").exists():
                _,_,prior = read(d)
                assert all(prior[k]==v for k,v in case.items())
                continue
            print(time.strftime("%H:%M:%S",time.gmtime()),"start",arm,case,flush=True)
            for port in CFG["api"].values():
                with urlopen(endpoint(port)+"/health",timeout=5) as r:
                    assert r.status==200
            w, q, seed = case["workload"], case["qps"], case["seed"]
            if w == "share":
                seq = share(a.trace, q, seed, a.count, a.offset)
                slo = CFG["share_timeout"]
            else:
                seq = synthetic(w, q, seed)
                slo = CFG["synthetic_timeout"]
            p = await run(cli, arm, case, seq, slo)
            if p["active_Gbps"] < .94*CFG["gbps"] or p["p99_release_ms"] > 150:
                raise RuntimeError(f"Review rate/arrival timing in {d}")
            complete(d,p)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("command",choices=["grid","share","pair"])
    ap.add_argument("prefix")
    ap.add_argument("--modes",nargs="+",default=["pd","static"])
    ap.add_argument("--workload",default="small_tiny")
    ap.add_argument("--qps",type=float,default=1.0)
    ap.add_argument("--rates",type=float,nargs="+",default=[1,4,20])
    ap.add_argument("--trace",default="share.gz")
    ap.add_argument("--count",type=int,default=100)
    ap.add_argument("--offset",type=int,default=0)
    ap.add_argument("--seed",type=int,default=20261228)
    ap.add_argument("--attempt",type=int,default=0)
    ap.add_argument("--lower",type=int,default=0)
    ap.add_argument("--upper",type=int,default=10000)
    asyncio.run(main(ap.parse_args()))
