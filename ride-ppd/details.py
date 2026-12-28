"""Expose paired, session-level observations without text, token IDs or hashes.

The rows are tied to actual engine steps and clock events by review.measure.
A subset load and an extra D recomputation are distinct physical quantities.
Queue and payload are contained within handoff, never added to it.
"""
from statistics import mean
from ride_ppd.common import BYTES
from ride_ppd.evidence import quantile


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
