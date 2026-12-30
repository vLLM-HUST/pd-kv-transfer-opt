"""Expose paired, session-level observations without text, token IDs or hashes.

The rows are tied to actual engine steps and clock events by review.measure.
A subset load and an extra D recomputation are distinct physical quantities.
Queue and payload are contained within handoff, never added to it.
"""
from statistics import mean, median
from ride_ppd.common import BYTES
from ride_ppd.evidence import quantile, read, union


def requests(facts,case):
    transport=case["status"].get("transport","full")
    for r in facts:
        remote=not r["local"]
        written=r["D_ext"]*BYTES
        surplus=r["size"]-written
        if remote and transport=="full":
            assert surplus==BYTES*(r["D_apc"]+1)
        else:
            assert surplus==0
        assert r["D_work"]+r["D_ext"]==r["add"]+r["D_tail"]+r["D_loss"]
        if remote:
            assert r["P_work"]+r["P_apc"]==r["n"]
        front=r["front_in"]+r["front_out"]+r.get("local_dispatch",0)
        handoff=r.get("handoff",0)
        rest=handoff-r.get("queue_ms",0)-r.get("rx_ms",0)
        assert rest>=-1e-6
        assert abs(front+r.get("p_api",0)+handoff+r["dto_first"]-r["ttft"])<1e-6
        def ms(k):
            return round(r.get(k,0.),6)
        yield dict(arm=case["arm"],mode=case["mode"],payload=transport,session=r["session"],
                   turn=r["turn"],lane=r["lane"],prefill="P" if remote else "D",
                   history=r["hist"],added=r["add"],out=r["out"],
                   P_hit=r.get("P_apc",0),P_work=r.get("P_work",0),
                   P_lost=r.get("P_loss",0),D_hit=r["D_apc"],D_lost=r["D_loss"],
                   D_incomplete=r["D_tail"],D_copied=r["D_ext"],D_work=r["D_work"],
                   bytes=r["size"],written_bytes=written,unused_bytes=surplus,
                   sent_ms=round((r["begin"]-case["origin"])/1e6,6),
                   ttft_ms=ms("ttft"),front_ms=round(front,6),P_ms=ms("p_api"),
                   handoff_ms=ms("handoff"),D_ms=ms("dto_first"),
                   inside_P_stage_ms=ms("stage_ms"),inside_handoff_queue_ms=ms("queue_ms"),
                   inside_handoff_receive_ms=ms("rx_ms"),inside_D_load_ms=ms("load_ms"),
                   tpot_ms=round((r["end"]-r["first"])/(r["out"]-1)/1e6,6) if r["out"]>1 else None,
                   e2e_ms=ms("elapsed"),worst_gap_ms=round(r["gap"]/1e6,6))


def by_arm(rows):
    groups={}
    for row in rows:
        if row["turn"]>1:
            groups.setdefault(row["arm"],[]).append(row)
    for arm,group in groups.items():
        result=dict(arm=arm,mode=group[0]["mode"],payload=group[0]["payload"],
                    followups=len(group),remote=sum(r["prefill"]=="P" for r in group),
                    bytes=sum(r["bytes"] for r in group),
                    unused_bytes=sum(r["unused_bytes"] for r in group))
        for key in ("ttft_ms","front_ms","P_ms","handoff_ms","D_ms",
                    "inside_P_stage_ms","inside_handoff_queue_ms",
                    "inside_handoff_receive_ms","inside_D_load_ms",
                    "tpot_ms","e2e_ms","worst_gap_ms"):
            data=[x[key] for x in group if x[key] is not None]
            result[key]=mean(data) if data else None
            if key in ("ttft_ms","tpot_ms","e2e_ms","worst_gap_ms"):
                result["p99_"+key]=quantile(data,.99) if data else None
        yield result


def queue_overlap(folder):
    """Intersect each D header wait with other requests' sender service.

    A send runs from entering the pacing loop through the final socket write.
    Such a period includes time waiting for the other P's shared rate credit.
    Neither one interval per counterparty nor the row sums are wall time.
    """
    rows,events,case=read(folder)
    turns={r["id"]:r["turn"] for r in rows}
    tx=[(e["begin"],e["ns"],e["inst"][-1],e["rid"]) for e in events if e["event"]=="send"]
    received=[d for d in events if d["event"]=="recv"]
    assert len(tx)==len(received)
    def occupancy(r):
        start,end=r["queued"],r["begin"]
        same,other=[],[]
        for a,b,lane,rid in tx:
            if rid==r["rid"] or b<=start or a>=end:
                continue
            clipped=(max(a,start),min(b,end))
            (same if lane==r["inst"][-1] else other).append(clipped)
        same_busy,any_busy=union(same),union(same+other)
        wait=end-start
        assert 0<=same_busy<=any_busy<=wait
        return wait,same_busy,any_busy-same_busy,wait-any_busy
    for tag in ("first","later"):
        g=[occupancy(e) for e in received if (turns[e["rid"]]==1)==(tag=="first")]
        if not g:
            continue
        total,same,other,empty=[sum(column) for column in zip(*g)]
        assert total==same+other+empty
        div=len(g)*1e6
        yield dict(arm=case["arm"],mode=case["mode"],transport=case["status"].get("transport","full"),
                   turns=tag,remote=len(g),mean_header_ms=total/div,same_P_ms=same/div,
                   other_P_only_ms=other/div,no_other_send_ms=empty/div,
                   same_P_pct=100*same/total if total else None,
                   any_P_pct=100*(same+other)/total if total else None)


def append_comparison(decisions,arms):
    """Contrast executed append positions with each matched static cell.

    No latency prediction or alternative policy is applied. This is a check
    of how well the measured shape represents requests using its decision.
    """
    profiles={(r["workload"],r["offered"]):r for r in arms if r["mode"]=="static"}
    groups={}
    for x in decisions:
        if not x["local"]:
            continue
        label=x["id"].rsplit("-",2)[0]
        cls="large" if x["cls"]=="huge" else x["cls"]
        p=profiles[cls+"_"+x["kind"],x["rate"]]
        assert p["t2_local"]==p["sessions"]
        assert x["D_work"]==x["D_tail"]+x["D_loss"]+x["add"]
        n=p["sessions"]
        groups.setdefault(label,[]).append((x,p["ap_added"]/n,p["ap_tail"]/n,
                                             p["ap_loss"]/n,p["ap_work"]/n))
    for label,g in groups.items():
        rows,add,tail,miss,work=zip(*g)
        yield dict(arm=label,local=len(g),added=sum(r["add"] for r in rows),
                   tail=sum(r["D_tail"] for r in rows),lost=sum(r["D_loss"] for r in rows),
                   actual=sum(r["D_work"] for r in rows),
                   median_added=median(r["add"] for r in rows),
                   median_work=median(r["D_work"] for r in rows),
                   median_work_ratio=median(r["D_work"]/r["add"] for r in rows),
                   tail_gt_added=sum(r["D_tail"]>r["add"] for r in rows),
                   no_full_page=sum(r["hist"]==r["D_tail"] for r in rows),
                   profile_added=sum(add),profile_tail=sum(tail),profile_lost=sum(miss),
                   profile_work=sum(work),profile_median_work=median(work),
                   profile_larger=sum(r["D_work"]<v for r,v in zip(rows,work,strict=True)),
                   profile_equal=sum(r["D_work"]==v for r,v in zip(rows,work,strict=True)))
