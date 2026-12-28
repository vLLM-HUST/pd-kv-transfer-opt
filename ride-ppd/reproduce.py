"""Reconstruct the tables from redacted event data using only Python 3.11+.

The full timestamps check is optional and uses the private CPU run archive.
Use --partial only for a staging area while measurements are under way.
"""
import argparse
import csv
import hashlib
from itertools import combinations
import json
import math
from pathlib import Path
import random

from compare import accepted, campaign
from check_margins import check as check_margins
from check_sampling import check as sampled
from capacity import assess
from traffic import account, budget
import details
from coverage_cells import audit as audit_cells
from bounds import endpoint, outcome, deadlines
from gateway_schedule import pairs as gateway_pairs
from ride_ppd.common import BYTES, CFG
from ride_ppd.review import measure, plan_times, FIRST, REST, RATES
from ride_ppd.summarize import arm_summary, point, contrasts, group_points, work_by_turn
from validate import probe, single, summarize_micro

BASE=Path(__file__).resolve().parents[1]/"results/2026-12-28-ride-ppd"


def obj(f):
    return json.loads(f.read_bytes())


def write_csv(f,rows):
    if rows:
        with f.open("w",encoding="utf-8",newline="") as stream:
            writer=csv.DictWriter(stream,fieldnames=rows[0].keys(),lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


def check_plan(cases):
    assert len(cases)==360
    rng=random.Random(20261228)
    keys=[(a+"_"+b,q) for a in FIRST for b in REST for q in RATES]
    rng.shuffle(keys)
    for j,(w,q) in enumerate(keys):
        seed=rng.randrange(2**31)
        skipped=[]
        while not plan_times(seed,q):
            skipped.append(seed)
            seed=rng.randrange(2**31)
        for k,mode in enumerate(("pd","static")[::(-1 if j%2 else 1)]):
            case=cases[2*j+k]
            assert case==dict(cell=j,workload=w,qps=q,seed=seed,empty=skipped,mode=mode,
                              sessions=len(plan_times(seed,q)))


def check_diagnostics(raw,dst):
    probes=[r for name in ("packed","longkv") for r in probe(raw/"out"/name)]
    assert len(probes)==26 and sum(r["equal"] for r in probes)==sum(r["target"] for r in probes)==832
    fields=list(dict.fromkeys(k for row in probes for k in row))
    write_csv(dst/"probes.csv",[{k:x.get(k) for k in fields} for x in probes])
    micro=[single(raw/f"out/{prefix}{i:03d}") for prefix,n in (("inter",60),("joint",15))
           for i in range(n)]
    for x in micro:
        if x["arrival"]=="overlap" and x["kind"]!="base":
            assert x["overlap"]==[x["n"]]
    summary=summarize_micro(micro)
    assert len(summary)==15 and all(x["repeats"]==5 for x in summary)
    write_csv(dst/"interference.csv",summary)
    write_csv(dst/"interference_trials.csv",micro)
    return dict(probe_pairs=len(probes),generated_equal=sum(x["equal"] for x in probes),
                bytes_read_back=sum(x.get("readback_bytes",0) for x in probes),
                verified_wire_bytes=sum(x.get("wire_bytes",0) for x in probes),micro_runs=len(micro))


def check_ride(raw):
    """Verify each guarded table against its archived endpoint summaries."""
    receipts={}
    for f in sorted((raw/"phases").glob("*/ready.json")):
        r=obj(f)
        c=r["identity"]
        assert r["ready"] and r["executor"]=="local" and r["job"]
        assert c["role"]=="ppd" and c["id"]=="ppd-"+f.parent.name
        n=r["status"]["entries"]
        items={}
        if r["table"]:
            cert=obj(raw/(f.parent.name+"table")/"subset.json")
            assert cert["table_sha256"]==r["table"]
            indices=[]
            for item in cert["measured"]:
                i=item["pair"]
                assert i%2==0 and 0<=i<360
                indices.extend([i,i+1])
                assert {item["pd"],item["static"]}=={f"grid{i:03d}",f"grid{i+1:03d}"}
                a,b=[obj(raw/"out"/item[k]/"summary.json") for k in ("pd","static")]
                assert a["config"]=="2P_2D" and b["config"]=="2P_2pD"
                assert a["workload"]==b["workload"] and a["qps"]==b["qps"]
                key=(*a["workload"].split("_",1),a["qps"])
                assert key==tuple(item["key"]) and key not in items
                items[key]=item["score"]
            assert list(items)==[tuple(x) for x in cert["keys"]]
            assert n and table_hash(raw/"out",indices)==r["table"]
        assert n==len(items)
        assert c["configuration_sha256"] not in receipts
        receipts[c["configuration_sha256"]]=items
    assert receipts
    return receipts


def table_hash(out, indices):
    h=hashlib.sha256()
    items={}
    for i in indices:
        p=obj(out/f"grid{i:03d}"/"summary.json")
        label=p["config"]
        name=f'{label}/{label}_{p["workload"]}_{p["qps"]}.json'
        assert name not in items
        items[name]=(json.dumps(p,sort_keys=True,indent=2)+"\n").encode()
    for k,b in sorted(items.items()):
        h.update(Path(k).name.encode())
        h.update(b)
    return h.hexdigest()


def within(p,m,receipts,facts=None):
    assert m["status"].get("transport","full")=="full"
    measured=receipts[p["identity"]]
    assert m["status"]["entries"]==len(measured)
    if m["mode"]=="dynamic":
        assert facts and measured
        for x in facts:
            if x["turn"]>1:
                canonical="large" if x["cls"]=="huge" else x["cls"]
                assert measured[canonical,x["kind"],x["rate"]]==x["score"]
    assert .94*CFG["gbps"]<=p["active_Gbps"]<=1.002*CFG["gbps"]
    assert p["p99_release_ms"]<=150
    assert m["slo"]==CFG["share_timeout" if m["workload"]=="share" else "synthetic_timeout"]


def grid(a, receipts, capacity):
    out=a.raw/"out"
    cases=obj(a.raw/"plans/grid.json")
    check_plan(cases)
    arms, pairs, points, table = [],[],[],{}
    bounds, sensitivity, paper_limits=[],[],[]
    for i in range(0,len(cases),2):
        dirs=[out/f"grid{j:03d}" for j in (i,i+1)]
        if not all((d/"done").exists() for d in dirs):
            assert a.partial or not any(d.exists() for d in dirs)
            continue
        r={}
        for j,d in enumerate(dirs):
            p,f,m=measure(d,timestamps=a.timestamps)
            assert all(m[k]==v for k,v in cases[i+j].items())
            rejected=a.raw/"rejected"/(m["arm"]+".stream.json")
            if rejected.exists() or "cache_restart" in m:
                original=obj(rejected)
                assert not original["accepted"] and original["arm"]==m["arm"]
                assert original["client_end"]<original["failure_at"]
                assert original["controller_end"]<original["failure_at"]
                assert m["cache_restart"]==hashlib.sha256(rejected.read_bytes()).hexdigest()
                assert original["hashes"]["events.jsonl.gz"]!=hashlib.sha256(
                    (d/"events.jsonl.gz").read_bytes()).hexdigest()
            within(p,m,receipts)
            capacity(p,f,m)
            assert p["success_rate"]>0
            mode=m["mode"]
            assert mode not in r
            r[mode]=(p,f,m)
        pd,st=r["pd"],r["static"]
        pairs.append(contrasts(pd,st))
        bounds.append(endpoint(pd,st))
        sensitivity.append(outcome(pd,st))
        paper_limits.extend(outcome(pd,st,s) for s in (10,30))
        A,B=arm_summary(*pd),arm_summary(*st)
        arms.extend([A,B])
        x=point(A,B)
        first,kind=x["workload"].split("_",1)
        key=(first,kind,x["offered"])
        assert key not in table and math.isfinite(x["score"])
        table[key]=x["score"]
        points.append(x)
    if not a.partial:
        assert 0<len(arms)==2*len(table)<=360
    write_csv(a.dest/"grid_bounds.csv",bounds)
    write_csv(a.dest/"grid_deadlines.csv",sensitivity)
    write_csv(a.dest/"grid_paper_limits.csv",paper_limits)
    return arms,pairs,points,table


def select_cases(items):
    groups={"all":items}
    for k in ("low","mid","10","high"):
        groups[k]=[x for x in items if x["tier"]==k]
    for k in FIRST:
        groups[k]=[x for x in items if x["workload"].startswith(k+"_")]
    for k in RATES:
        groups["q"+str(k)]=[x for x in items if x["offered"]==k]
    for k in REST:
        groups[k]=[x for x in items if x["workload"].split("_",1)[1]==k]
    return [group_points(k,v) for k,v in groups.items() if v]


def heldout(a,receipts,table,capacity):
    cases=obj(a.raw/"plans/heldout.json")
    assert cases==campaign()
    records, compares, decisions=[],[],[]
    bounds=[]
    chosen=set() if a.partial else set(obj(a.raw/"plans/selection.json")["heldout"])
    if not a.partial:
        assert chosen and chosen<={g["prefix"] for g in cases}
    for case in cases:
        dirs=[accepted(a.raw,case["prefix"]+f"{i:03d}") for i in range(3)]
        if not all((d/"done").exists() for d in dirs):
            if a.partial:
                continue
            assert case["prefix"] not in chosen and not any(d.exists() for d in dirs)
            continue
        assert a.partial or case["prefix"] in chosen
        results={}
        for d,mode in zip(dirs,case["modes"],strict=True):
            p,f,m=measure(d,table,a.timestamps)
            within(p,m,receipts,f)
            capacity(p,f,m)
            assert all(m[k]==v for k,v in case["params"].items()) and m["mode"]==mode
            results[mode]=(p,f,m)
            records.append(dict(stage=case["stage"],**arm_summary(p,f,m)))
            if mode=="dynamic":
                for row in f:
                    if row["turn"]>1:
                        decisions.append({k:row[k] for k in ("id","session","turn","lane","hist","add",
                            "target","qps","cls","kind","rate","score","rule","local","paper","source",
                            "nominal_rate","nominal","session_rate","session_only","decision_us",
                            "D_tail","D_loss","D_work","size","ttft")})
        bounds.extend(endpoint(results["pd"],results[m]) for m in ("static","dynamic"))
        for left,right in combinations(("pd","static","dynamic"),2):
            compares.append(dict(stage=case["stage"],**contrasts(results[left],results[right])))
    write_csv(a.dest/"heldout_bounds.csv",bounds)
    return records,compares,decisions


def verify_client(a,receipts,table,capacity):
    """Match both PD and Static on the same client and RIDE snapshot as Dynamic."""
    base=a.raw/"out"
    dirs=[base/f"rerun1r{i:03d}" for i in (0,1)]
    if not all((d/"done").exists() for d in dirs):
        assert a.partial or not any(d.exists() for d in dirs)
        return 0
    dyn=measure(accepted(a.raw,"sg1r002"),table,a.timestamps)
    arms,checks=[],[]
    for i,d in enumerate(dirs):
        before=measure(base/f"sg1r{i:03d}",timestamps=a.timestamps)
        after=measure(d,timestamps=a.timestamps)
        p,f,m=after
        assert m["mode"]==("pd","static")[i]
        within(p,m,receipts,f)
        assert p["identity"]==dyn[0]["identity"]
        capacity(*after)
        arms.append(after)
        for k,x,y in (("client_repeat",before,after),("one_client",after,dyn)):
            checks.append(dict(condition=k,**contrasts(x,y)))
    checks.append(dict(condition="one_client",**contrasts(arms[0],arms[1])))
    write_csv(a.dest/"client_checks.csv",checks)
    write_csv(a.dest/"same_client.csv",[arm_summary(*x) for x in [*arms,dyn]])
    return 2


def run(a):
    if not __debug__:
        raise RuntimeError("Use Python without -O for validation")
    a.dest.mkdir(exist_ok=True,parents=True)
    raw=a.raw
    config=obj(raw/"platform.json")
    assert hashlib.sha256((Path(__file__).parent/"experiment.json").read_bytes().replace(
        b"\r\n",b"\n")).hexdigest()==config["experiment_sha256"]
    assert config["bytes_per_token"]==BYTES
    assert set(config["instances"])==set(CFG["slots"])
    receipts=check_ride(raw)
    info=check_diagnostics(raw,a.dest)
    if (raw/"out/gap000/done").exists():
        write_csv(a.dest/"margins.csv",check_margins(raw/"out"))
    if (raw/"out/sample000/done").exists():
        sample=sampled(raw/"out")
        write_csv(a.dest/"sampling.csv",sample)
        info["sample_contrasts"]=len(sample)
    if (raw/"out/gw059/done").exists():
        gateway=gateway_pairs(raw/"out")
        write_csv(a.dest/"gateway.csv",gateway)
        info["gateway_pairs"]=len(gateway)
    pilot=[measure(raw/f"out/pmini{i:03d}", timestamps=a.timestamps)for i in range(2)]
    contrasts(*pilot)
    for p,_,m in pilot:
        within(p,m,receipts)
    write_csv(a.dest/"pilot.csv",[arm_summary(*x)for x in pilot])
    caches,misses,wire,slo,turns,traces=[],[],[],[],[],[]
    def capacity(*arm):
        wire.append(account(*arm))
        slo.extend(deadlines(arm[1],arm[2]))
        if "cell" not in arm[2]:
            turns.extend(work_by_turn(arm[1],arm[2]))
            traces.extend(details.requests(arm[1],arm[2]))
        totals,detail=assess(*arm,config,raw/"out"/arm[2]["arm"])
        caches.extend(totals)
        misses.extend(detail)
    arms,pairs,points,table=grid(a,receipts,capacity)
    stats=select_cases(points)
    write_csv(a.dest/"grid_runs.csv",arms)
    write_csv(a.dest/"grid_match.csv",pairs)
    write_csv(a.dest/"grid_cells.csv",points)
    write_csv(a.dest/"grid_groups.csv",stats)
    info.update(grid_endpoints=len(arms),grid_cells=len(points),grid_all_local=sum(x["x"] for x in points),
                grid_requests=sum(x["requested"] for x in arms),grid_tokens=sum(x["tokens"] for x in arms),
                grid_bytes=sum(x["bytes"] for x in arms),grid_late=sum(x["t1_late"]+x["t2_late"] for x in arms),
                grid_matched_pairs=sum(x["requests"] for x in pairs),
                grid_different_answers=sum(x["changed_answers"] for x in pairs),
                grid_different_histories=sum(x["changed_contexts"] for x in pairs))
    digest=table_hash(raw/"out",sorted(int(r["arm"][4:]) for r in arms))
    info["table_sha256"]=digest
    for mapping in receipts.values():
        for key,value in mapping.items():
            assert table[key]==value
    if not a.partial:
        freeze=obj(raw/"plans/selection.json")
        assert freeze["measured"]==[i for i in range(0,360,2)
                                   if (raw/"out"/f"grid{i:03d}"/"done").exists()]
        assert freeze["sha256"]==digest and len(table)==len(freeze["measured"])
    records,compares,decisions=heldout(a,receipts,table,capacity)
    info["repeat_client_runs"]=verify_client(a,receipts,table,capacity)
    write_csv(a.dest/"heldout_runs.csv",records)
    write_csv(a.dest/"heldout_match.csv",compares)
    write_csv(a.dest/"decisions.csv",decisions)
    coverage=audit_cells(raw,points,decisions,a.partial)
    write_csv(a.dest/"coverage.csv",coverage)
    used={("large" if x["cls"]=="huge" else x["cls"],x["kind"],x["rate"]) for x in decisions}
    assert used<=set(table)
    info.update(heldout_runs=len(records),heldout_requests=sum(x["requested"] for x in records),
                used_cells=len(used),lookups=len(decisions),selected_D=sum(x["local"] for x in decisions),
                below512=sum(x["add"]<512 for x in decisions),
                bypass_changes=sum(x["paper"]!=x["source"] for x in decisions),
                nominal_known=sum(x["nominal"] is not None for x in decisions),
                nominal_changes=sum(x["paper"]!=x["nominal"] for x in decisions if x["nominal"] is not None),
                session_known=sum(x["session_only"] is not None for x in decisions),
                session_changes=sum(x["paper"]!=x["session_only"] for x in decisions if x["session_only"] is not None))
    if (raw/"out/cutkv/probe.json").exists():
        from resident_check import numerical, compare
        probes=numerical(raw)
        fields=list(dict.fromkeys(k for row in probes for k in row))
        write_csv(a.dest/"resident_probes.csv",[{k:x.get(k) for k in fields} for x in probes])
        diagnostic=compare(raw,table,a.timestamps)
        if not a.partial:
            assert diagnostic["resident_runs"]
        for name,items in diagnostic.items():
            write_csv(a.dest/(name+".csv"),items)
        for x in diagnostic["resident_runs"]:
            _,facts,case=measure(raw/"out"/x["arm"],timestamps=a.timestamps)
            traces.extend(details.requests(facts,case))
        info["resident_probes"]=len(probes)
        info["resident_runs"]=len(diagnostic["resident_runs"])
    write_csv(a.dest/"work_by_turn.csv",turns)
    write_csv(a.dest/"by_request.csv",traces)
    write_csv(a.dest/"followup_latency.csv",list(details.by_arm(traces)))
    write_csv(a.dest/"deadlines.csv",slo)
    write_csv(a.dest/"traffic.csv",wire)
    write_csv(a.dest/"budget.csv",budget(obj(raw/"plans/grid.json"),wire))
    write_csv(a.dest/"cache_capacity.csv",caches)
    write_csv(a.dest/"cache_losses.csv",misses)
    info["cache"]={s:{k:sum(r[k] for r in caches if r["instance"].startswith(s))
                      for k in ("possible","lost","basic","forced","residual","over","misses","forced_reqs","after_running")}
                   for s in ("P","D")}
    assert not any(r["over"] for r in caches), "review cache release assumptions"
    s=json.dumps(info,indent=2,allow_nan=False)+"\n"
    (a.dest/"checks.json").write_bytes(s.encode())
    print(s)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--raw",type=Path,default=BASE/"raw")
    ap.add_argument("--dest",type=Path,default=BASE/"tables")
    ap.add_argument("--partial",action="store_true")
    ap.add_argument("--timestamps",action="store_true")
    run(ap.parse_args())
