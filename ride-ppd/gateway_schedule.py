"""Fixed interleaved paired schedule and independent tabulation."""
import random
from statistics import mean, median
import json

from ride_ppd.evidence import read
from validate import single


def plan():
    rng=random.Random(229)
    pairs=[]
    for n in (20,200):
        for repeat in range(5):
            cases=["base","full","append"]
            rng.shuffle(cases)
            for case in cases:
                first=((len(pairs)//2)%2==0)
                for direct in (first,not first):
                    pairs.append(dict(n=n,repeat=repeat,kind=case,direct=direct))
    return pairs


def forward_parts(rows,events):
    """Client-to-application wait includes dispatch and HTTP scheduling."""
    indexed={k:{e["rid"]:e for e in events if e["event"]==k}
             for k in ("route","dto","dfirst")}
    parts=[]
    for x in rows:
        key=x["id"]
        a=indexed["route"][key]
        ts=[x["begin"],a["received"],a["decision"],a["decided"],
            indexed["dto"][key]["ns"],indexed["dfirst"][key]["ns"],x["first"]]
        assert ts==sorted(ts)
        parts.append([(b-a)/1e6 for a,b in zip(ts,ts[1:])])
    names=["client_to_handler_ms","parse_ms","policy_ms","before_post_ms",
           "D_response_ms","return_ms"]
    means=dict(zip(names,map(mean,zip(*parts)),strict=True))
    means["outside_D_ms"]=sum(v for k,v in means.items() if k!="D_response_ms")
    assert abs(means["D_response_ms"]+means["outside_D_ms"]-
               mean((x["first"]-x["begin"])/1e6 for x in rows))<1e-6
    return means


def pairs(out):
    result=[]
    expected=plan()
    record=json.loads((out.parent/"phases/resident/ready.json").read_bytes())
    expected_id=record["identity"]["configuration_sha256"]
    for j in range(0,len(expected),2):
        paths={}
        for k in (j,j+1):
            p=expected[k]
            d=out/f"gw{k:03d}"
            r,e,c=read(d)
            s=single(d)
            [start]=[row for row in e if row["event"]=="begin"]
            assert start["config"]==expected_id and start["mode"]=="probe"
            assert not c["status"]["inflight"] and not c["status"]["errors"]
            assert all(p[m]==s[m] for m in ("n","kind","repeat"))
            assert all(o==p["n"] for o in s["overlap"])
            assert c["status"]["requests"]==(0 if p["direct"] else len(r))
            assert sum(row["event"]=="route" for row in e)==c["status"]["requests"]
            paths[p["direct"]]=(s,r,e)
        a,u,_=paths[True]
        b,v,ev=paths[False]
        assert [(x["prompt"],x["seed"],x["out"]) for x in u]==[(x["prompt"],x["seed"],x["out"]) for x in v]
        result.append(dict(n=a["n"],kind=a["kind"],repeat=a["repeat"],direct=a["arm"],ride=b["arm"],
            background_output=a["out"], direct_s=a["makespan"],ride_s=b["makespan"],
            direct_tps=a["out"]/a["makespan"],ride_tps=b["out"]/b["makespan"],
            tps_change_pct=100*(a["makespan"]/b["makespan"]-1),
            direct_tpot=a["tpot"],ride_tpot=b["tpot"],
            tpot_change_pct=100*(b["tpot"]/a["tpot"]-1),
            direct_ttft=a["ttft"],ride_ttft=b["ttft"],
            direct_worst=a["worst"],ride_worst=b["worst"],
            **forward_parts(v[1:1+a["n"]],ev)))
    return result


def interference(trials):
    for n in sorted({x["n"] for x in trials}):
        for route in ("direct","ride"):
            times={(x["repeat"],x["kind"]):x[route+"_tpot"] for x in trials if x["n"]==n}
            assert len(times)==15
            for kind in ("full","append"):
                changes=[100*(times[i,kind]/times[i,"base"]-1) for i in range(5)]
                yield dict(n=n,route=route,kind=kind,repeats=len(changes),
                           median_change_pct=median(changes),min_change_pct=min(changes),
                           max_change_pct=max(changes))
