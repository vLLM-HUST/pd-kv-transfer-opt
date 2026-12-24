"""Validate full resume correspondence including actual page loads on both TP ranks."""
from evidence import ROOT, read, records, batches, write, load, NS
from collections import Counter, defaultdict


def inspect(d):
    x=load(d)
    events={}
    mapped={v["d_id"]:(a,i) for a,arm in x.items() for i,v in arm["vs"].items()}
    for ev in records(d/"events-D.jsonl.gz"):
        if ev["event"] not in ("end_loaded","end_saved"):continue
        a,i=mapped[ev["request"].split("-0-")[0]]
        assert ev["rank"] in (0,1) and ev["bytes"]==53166080
        k=(i,ev["rank"],ev["event"])
        assert k not in events and ev["begin"]<=ev["ts_ns"]<=x[a]["rqs"][i]["first"]
        events[k]=ev
    for a,arm in x.items():
        if arm["cfg"].get("checkpoint","none")=="none":continue
        before={}
        rows=arm["rqs"]
        for i,v in sorted(arm["vs"].items(),key=lambda u:u[1]["start"]):
            if v["why"]=="full_reference":continue
            r=rows[i]
            j=r["lane"]
            at=v.get("resume_end")
            prev=before.get(j)
            if at is not None:
                assert prev and at==rows[prev]["n"]-1<=r["ctx"]
                assert r["local"] and at%2048 and at<r["n"]-1
            if v.get("keep_end"):
                assert v["keep_end"]==r["n"]-1 and v["keep_end"]%2048
            row=dict(arm=a,request=i,prior=prev,turn=r["k"],n=r["n"],wanted=at,
                reused=r["n"]-r["d"] if r["local"] else None,d=r["d"],fa=r["fa"],ssm=r["ssm"])
            for action in ("end_saved","end_loaded"):
                es=[events.get((i,k,action)) for k in (0,1)]
                assert bool(es[0])==bool(es[1]),i
                matched=None
                if es[0]:
                    if action=="end_saved":
                        assert all(e["boundary"]==v["keep_end"] for e in es)
                    else:
                        assert at==r["n"]-r["d"] and all(e["boundary"]==at for e in es)
                        for k,e in enumerate(es):
                            old=events[prev,k,"end_saved"]
                            assert old["boundary"]==at and old["ts_ns"]<e["begin"]
                            if arm["cfg"].get("audit"):
                                assert len(e["digests"])==4 and all(e["digests"])
                                assert old["digests"]==e["digests"]
                                matched=8
                    row[action+"_bytes"]=sum(e["bytes"]for e in es)
                    row[action+"_ms"]=(max(e["ts_ns"]for e in es)-min(e["begin"]for e in es))/1e6
                else:
                    row[action+"_bytes"]=0
                    row[action+"_ms"]=None
                    if action=="end_loaded" and at:
                        assert r["n"]-r["d"]!=at
                if action=="end_loaded":row["matched_hashes"]=matched
            before[j]=i
            yield row


def main():
    detail=[]
    for d in batches():
        if any(read(d/a/'config.json').get("checkpoint","none")!="none" for a in read(d/"D.json")["arms"]):
            detail.extend(inspect(d))
    if detail:write(ROOT/"study/tails.csv",detail)
    print(Counter(v["arm"] for v in detail if v["end_loaded_bytes"]))


if __name__=="__main__":main()
