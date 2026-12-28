"""Fixed interleaved paired schedule and independent tabulation."""
import random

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


def pairs(out):
    result=[]
    expected=plan()
    for j in range(0,len(expected),2):
        paths={}
        for k in (j,j+1):
            p=expected[k]
            d=out/f"gw{k:03d}"
            r,e,c=read(d)
            s=single(d)
            assert all(p[m]==s[m] for m in ("n","kind","repeat"))
            assert all(o==p["n"] for o in s["overlap"])
            assert c["status"]["requests"]==(0 if p["direct"] else len(r))
            assert sum(row["event"]=="route" for row in e)==c["status"]["requests"]
            paths[p["direct"]]=(s,r)
        a,u=paths[True]
        b,v=paths[False]
        assert [(x["prompt"],x["seed"],x["out"]) for x in u]==[(x["prompt"],x["seed"],x["out"]) for x in v]
        result.append(dict(n=a["n"],kind=a["kind"],repeat=a["repeat"],direct=a["arm"],ride=b["arm"],
            background_output=a["out"], direct_s=a["makespan"],ride_s=b["makespan"],
            direct_tps=a["out"]/a["makespan"],ride_tps=b["out"]/b["makespan"],
            tps_change_pct=100*(a["makespan"]/b["makespan"]-1),
            direct_tpot=a["tpot"],ride_tpot=b["tpot"],
            tpot_change_pct=100*(b["tpot"]/a["tpot"]-1),
            direct_ttft=a["ttft"],ride_ttft=b["ttft"],
            direct_worst=a["worst"],ride_worst=b["worst"]))
    return result
