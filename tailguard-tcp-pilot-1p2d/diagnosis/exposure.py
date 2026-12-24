"""Integrate each P request's observable queue exposure, including head-of-line effects."""
from rebuild import HERE, NS, records, write, stats
from collections import Counter
from bisect import bisect_right
import csv
import json


class Integral:
    def __init__(self, spans):
        self.x=[]
        self.y=[]
        total=0
        for lo,hi in spans:
            assert lo<=hi and (not self.x or self.x[-1]<=lo)
            self.x.extend((lo,hi))
            self.y.extend((total,total+hi-lo))
            total+=hi-lo

    def __call__(self,t):
        i=bisect_right(self.x,t)-1
        if i<0:
            return 0
        return self.y[i]+(t-self.x[i] if i%2==0 else 0)


def queue(root):
    client=list(records(root/"client.jsonl.gz"))
    start=next(r["window_start"] for r in client if "window_start" in r)
    end=start+300*NS
    events=sorted((e for path in root.glob("events-*.gz") for e in records(path)
                   if e["instance"]=="P0"),key=lambda e:e["ts_ns"])
    ticks=[x for x in events if x["event"]=="tick"]

    def denial(x):
        return x["why"]=="allocation" and not x["work"]

    def would_fit(x):
        if not denial(x):
            return False
        _,_,req,free,_,reserve=x["denial"]
        return req+reserve<=free+x["exclusive"]

    spans={}
    for name,fn in (("capacity",denial),("fits",would_fit),
                    ("other_empty",lambda e:not e["work"] and not denial(e)),
                    ("work",lambda e:e["work"]>0)):
        spans[name]=Integral((x["begin"],x["ts_ns"]) for x in ticks if fn(x))
        spans[name+"_span"]=Integral((x["begin"],y["begin"]) for x,y in zip(ticks,ticks[1:]) if fn(x))
    spans["runner"]=Integral((e["begin"],e["step_ns"]) for e in events if e["event"]=="sample_step")
    with (root/"lifecycle.csv").open() as f:
        lifecycle={r["id"]:r for r in csv.DictReader(f)}
    admit={k:int(r["admit_ns"]) for k,r in lifecycle.items() if r["admit_ns"]}
    rows={}
    for r in client:
        k=r.get("id")
        if k not in admit or r["state"]!="done":
            continue
        lo,hi=r["start"],admit[k]
        assert hi>=lo
        rows[k]=dict(id=k,p_ms=(r["p_end"]-lo)/1e6,until_admit_ms=(hi-lo)/1e6,
                     **{name+"_ms":(fn(hi)-fn(lo))/1e6 for name,fn in spans.items()})
        for field in ("before_send_ms","sending_ms","after_send_ms","ack_free_ms","hold_ms","blocks"):
            rows[k][field]=float(lifecycle[k][field])
    write(root/"exposure.csv",list(rows.values()))
    return rows


if __name__=="__main__":
    a,b=[queue(HERE/x) for x in "AB"]
    common=sorted(a.keys() & b.keys())
    out={"n":len(common)}
    for field in next(iter(a.values())):
        if field=="id":
            continue
        x,y=[sum(r[k][field] for k in common)/len(common) for r in (a,b)]
        out[field]=dict(A=x,B=y,delta=y-x)
    (HERE/"exposure.json").write_text(json.dumps(out,indent=2)+"\n")
    print(out)
