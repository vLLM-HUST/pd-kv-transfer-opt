"""Audit the matched prefix counts, socket records and disagreement scores."""
from collections import defaultdict
from statistics import median
from ride_ppd.evidence import read
from ride_ppd.common import BYTES


def check(out):
    r,e,m=read(out/"gap000")
    regular,_,_=read(out/"sample000")
    ref={(x["group"],x["index"]):x for x in regular}
    groups=defaultdict(dict)
    events=defaultdict(lambda:defaultdict(list))
    for row in e:
        assert row["event"] not in ("error","wire_error")
        events[row["rid"]][row["event"]].append(row)
    assert len(r)==m["status"]["requests"]==48 and not m["status"]["errors"]
    for row in r:
        g,i=row["group"],row["index"]
        prior=ref[("greedy" if g=="solo" else "greedy_"+g,i)]
        assert prior["prompt"]==row["prompt"] and row["n"]==row["out"]==128
        assert i not in groups[g]
        groups[g][i]=row
        z=events[row["id"]]
        assert all(x["apc"]==0 for x in z["step"])
        if g=="wire":
            [b],[h],[q]=z["send"],z["recv"],z["load"]
            assert b["size"]==h["size"]==128*BYTES
            assert b["sha"]==h["sha"] and len(h["sha"])==64
            assert len(q["checked"])==64 and q["copied"]==127
        else:
            assert not z["send"] and not z["load"]
    results=[]
    assert len(m["measures"])==48
    for a,b in [("solo","batch"),("solo","wire"),("batch","wire")]:
        ds=[x for x in m["measures"] if x["a"]==a and x["b"]==b]
        assert sorted(x["index"] for x in ds)==list(range(16))
        for x in ds:
            u,v=groups[a][x["index"]],groups[b][x["index"]]
            assert x["prefix"] in range(129) and (u["answer"]==v["answer"])==(x["prefix"]==128)
        different=[x for x in ds if x["prefix"]<128]
        ranks=[r[s+"_rank"] for r in different for s in ("a","b")]
        gaps=[r[s+"_gap"] for r in different for s in ("a","b")]
        valid=[x for x in gaps if x is not None]
        results.append(dict(left=a,right=b,diverged=len(different),
                            same_first=sum(x["prefix"]>0 for x in ds),
                            lowest_prefix=min(x["prefix"] for x in ds),
                            missing=sum(k is None for k in ranks),
                            tie_on_either_side=sum(0 in (x["a_gap"],x["b_gap"]) for x in different),
                            worst_rank=max([k for k in ranks if k is not None],default=None),
                            median_gap=median(valid) if valid else None,max_gap=max(valid,default=None),
                            max_first_abs_logp=max(x["first_abs_logp"] for x in ds),
                            same_as_no_logprobs=sum(groups[b][i]["answer"]==ref[
                              "greedy" if b=="solo" else "greedy_"+b,i]["answer"]for i in range(16))))
    return results
