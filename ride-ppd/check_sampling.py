"""Validate the isolated seed and mixture experiment on redacted logs."""
from collections import defaultdict
from statistics import mean, median

from ride_ppd.common import BYTES
from ride_ppd.evidence import read


def check(out):
    r,e,m=read(out/"sample000")
    xs,_,_=read(out/"grid004")
    ref={x["session"]:x for x in xs if x["turn"]==1}
    events=defaultdict(lambda:defaultdict(list))
    for x in e:
        assert x["event"] not in ("error","wire_error")
        events[x["rid"]][x["event"]].append(x)
    s=m["status"]
    assert s["inflight"]==s["errors"]==0 and len(r)==s["requests"]==160
    tables=defaultdict(dict)
    for row in r:
        g,i=row["group"],row["index"]
        z=events[row["id"]]
        base=ref[i]
        assert row["prompt"]==base["prompt"] and row["n"]==row["out"]==128
        assert row["temperature"]==(0 if "greedy" in g else .8)
        assert row["seed"]==base["seed"]+(g=="other_seed")
        [a]=z["route"]
        assert a["lane"]==i%2 and a["local"]==row["local"]==("wire" not in g)
        assert all(step["apc"]==0 for step in z["step"])
        assert all(f["preemptions"]==0 for f in z["finish"])
        [d]=[x for x in z["step"] if x["inst"].startswith("D")]
        if row["local"]:
            assert d["take"]==128 and not z["load"] and not z["send"]
        else:
            [b],[h],[q]=z["send"],z["recv"],z["load"]
            assert b["size"]==h["size"]==128*BYTES
            assert b["sha"]==h["sha"] and len(b["sha"])==64
            assert q["copied"]==127 and len(q["checked"])==64
            assert d["take"]==1
        assert row["ok"] and i not in tables[g]
        tables[g][i]=row
    assert all(len(rows)==16 for rows in tables.values()) and len(tables)==10
    pairs=[]
    for obs in m["pairs"]:
        a,b=obs["a"],obs["b"]
        assert len(obs["prefix"])==16
        for i,k in enumerate(obs["prefix"]):
            assert 0<=k<=128 and (k==128)==(tables[a][i]["answer"]==tables[b][i]["answer"])
        pairs.append(dict(left=a,right=b,total=16,identical=obs["prefix"].count(128),
                          same_first=sum(k>0 for k in obs["prefix"]),
                          mean_lcp=mean(obs["prefix"]),median_lcp=median(obs["prefix"]),
                          min_lcp=min(obs["prefix"]),max_lcp=max(obs["prefix"])))
    return pairs
