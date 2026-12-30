"""Join frozen workload plans to measured scores and actual lookup counts."""
from collections import Counter
import json

from demand import conditions, index, payload, propose


def load(path):
    return json.loads(path.read_bytes())


def audit(raw,points,decisions,partial):
    plan=load(raw/"plans/grid.json")
    profiles=index(raw)
    compiled={(*x["workload"].split("_",1),x["offered"]):x for x in points}
    consulted=Counter(("large" if x["cls"]=="huge" else x["cls"],x["kind"],x["rate"])
                       for x in decisions)
    assert set(consulted)<=set(compiled)
    assert sum(consulted.values())==len(decisions)
    reasons={k:set() for k in profiles}
    forecast=Counter()
    used=Counter()
    main=Counter()
    confirmed=any(x["id"].startswith("stable1r") for x in decisions)
    for f in sorted((raw/"plans").glob("*.json")):
        obj=load(f)
        if not isinstance(obj,dict) or "additional" not in obj:
            continue
        if partial and any(not (raw/"out"/(s+"%03d"%conditions()[s]["modes"].index("static"))/"done").exists()
                           for s in obj["sources"]):
            continue
        wanted,_,counts=propose(raw,obj["sources"],obj["failed"])
        assert wanted==obj["needed"]
        assert {tuple(row["key"]):row["requests"] for row in obj["cells"]}==dict(counts)
        assert all(profiles[tuple(x["key"])]==x["pair"] for x in obj["cells"])
        assert set(obj["additional"])<=set(wanted)
        assert obj["bytes"]==sum(payload(plan[j]) for i in obj["additional"] for j in (i,i+1))
        forecast.update(counts)
        for k in counts:
            reasons[k].add(f.stem)
            if not partial:
                assert k in compiled
    for x in decisions:
        size="large" if x["cls"]=="huge" else x["cls"]
        k=size,x["kind"],x["rate"]
        assert compiled[k]["x"]==x["local"]
        if not (confirmed and x["id"].startswith("sg1r")):
            main[k]+=1
        if x["id"].startswith("stable1r" if confirmed else "sg1r"):
            used[k]+=1
    result=[]
    for k,i in sorted(profiles.items()):
        p=compiled.get(k,{})
        result.append(dict(pair=i,context=k[0],kind=k[1],qps=k[2],
                           measured=int(k in compiled),score=p.get("score"),
                           action=("D" if p["x"] else "P") if p else None,
                           PD=p.get("pd"),Static=p.get("static"),
                           planned_payload=sum(payload(row)for row in plan[i:i+2]),
                           reason="+".join(sorted(reasons[k])),anticipated=forecast[k],
                           lookups=consulted[k],primary_lookups=main[k],share_1qps=used[k]))
    assert len(result)==180
    return result
