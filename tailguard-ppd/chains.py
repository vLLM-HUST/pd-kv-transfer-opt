"""Reconstruct wall time on whole session chains, preserving tools and drain.

The last-finishing session is selected *after* measurement. Arrival-to-first is
on the client clock. Time overlapping a stream is only an observation; this
script makes no claim that removing it would advance the finish by that much.
"""
from collections import defaultdict
from statistics import mean
from bisect import bisect_right
from evidence import ROOT, NS, area, read, batches, load, records, write, quant


def chains(a, x):
    z=x["window"]
    lanes=defaultdict(list)
    for i,v in x["vs"].items():
        if v["start"]>=z:lanes[v["features"]["lane"]].append(v)
    result=[]
    for j,vs in sorted(lanes.items()):
        vs.sort(key=lambda v:v["k"])
        first=vs[0]
        assert all(y["k"]==r["k"]+1 and r["end"]<=y["start"] for r,y in zip(vs,vs[1:]))
        entry=(first["start"]-z)/NS
        tool=sum(v["features"]["gap"] for v in vs[1:])
        dt=sum(v["start"]-u["end"] for u,v in zip(vs,vs[1:]))/NS
        wait=sum(v["tokens"][0]-v["start"] for v in vs)/NS
        after=sum(v["end"]-v["tokens"][0] for v in vs)/NS
        elapsed=(vs[-1]["end"]-z)/NS
        assert abs(entry+dt+wait+after-elapsed)<1e-6
        side=first.get("executor",first["decode"])
        assert all(v.get("executor",v["decode"])==side for v in vs)
        result.append(dict(arm=a,side=side,lane=j,first=first["id"],last=vs[-1]["id"],
            n=len(vs),output=sum(len(v["tokens"]) for v in vs),entry_s=entry,tool_s=tool,
            gap_overhead_s=dt-tool,ttft_sum_s=wait,reply_sum_s=after,finish_s=elapsed))
    finish=max(v["finish_s"] for v in result)
    for r in result:
        r["last_global"]=int(r["finish_s"]==finish)
        r["last_side"]=int(all(q["finish_s"]<=r["finish_s"] for q in result if q["side"]==r["side"]))
        r["alone_s"]=max(0.,r["finish_s"]-max(q["finish_s"] for q in result if q!=r))
    return result


def exposure(a,x):
    z=x["window"]
    requests={i:v for i,v in x["vs"].items() if v["start"]>=z}
    phase=x["cfg"].get("phase","native")
    first_run={}
    for d,b,t,bt,sampled in x["steps"]:
        for i in bt:first_run[i]=min(b,first_run.get(i,b))
    for side in ("D0","D1"):
        subset={i:v for i,v in requests.items() if v["decode"]==side}
        rows=[]
        for i,v in subset.items():
            start=v["start"]
            submit=v["d_submit"]
            run=first_run[i]
            # Distinguish existing streams from future arrivals. The age
            # count below uses only tokens that have actually reached the client.
            older=[u for u in subset.values() if u["tokens"][0]<start<u["end"]]
            known=max((bisect_right(u["tokens"],start) for u in older),default=0)
            def concurrent(l,r):
                return area([(max(t["tokens"][0],l),min(t["end"],r))
                    for t in subset.values() if min(t["end"],r)>max(t["tokens"][0],l)])
            assert start<=submit<=run<=v["tokens"][0]
            rows.append(dict(id=i,active=len(older),known=known,
                ttft=(v["tokens"][0]-start)/NS,
                until=(run-start)/NS,
                outside=(submit-start)/NS,inside=(run-submit)/NS,
                during=concurrent(start,run),during_in=concurrent(submit,run)))
        for name,items in (("all",rows),("no_output",[r for r in rows if not r["active"]]),
             ("already_output",[r for r in rows if r["active"]]),
             ("512_seen",[r for r in rows if r["known"]>=512])):
            if not items:continue
            peak=max(items,key=lambda r:r["ttft"])
            yield dict(arm=a,phase=phase,side=side,group=name,n=len(items),
                **{key+"_s":mean(r[key] for r in items) for key in
                    ("ttft","until","outside","inside","during","during_in")},
                p95_s=quant((r["ttft"] for r in items),.95),max_s=peak["ttft"],longest=peak["id"],
                overlap_longest_s=peak["during"],tokens_seen_at_arrival=peak["known"])


def main():
    paths=[];marked=[]
    for d in batches()+batches(whole=True):
        for a in read(d/"D.json")["arms"]:
            cfg=read(d/a/"config.json")
            if cfg.get("design") not in ("warm","cold"):continue
            if cfg["mode"] in ("mirror","replicas","whole_p"):
                rows=list(records(d/a/"client.jsonl.gz"))
                x=dict(vs={r["id"]:r for r in rows if "id" in r},window=next(r["window"]for r in rows if "window"in r))
            else:
                x=load(d)[a]
                marked.extend(exposure(a,x))
            c=chains(a,x)
            assert sum(r["last_global"]for r in c)==1
            paths.extend(c)
    write(ROOT/"study/chains.csv",paths)
    write(ROOT/"study/overlap.csv",marked)
    print(len(paths),"chains",len(marked),"arrival/stream groups")


if __name__=="__main__":main()
