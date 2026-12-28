"""Critical sessions and finite-window comparisons. No simulated events."""
from collections import defaultdict
from statistics import mean, median

from ride_ppd.common import CFG
from ride_ppd.evidence import read, quantile


def completion(root, runs):
    """Only disjoint intervals on one observed session are additive.

    Different policies may have different last finishers. Neither the sum
    across sessions nor the link lower bound is an elapsed time component.
    """
    for x in runs:
        events, _, case = read(root/"out"/x["arm"])
        sessions=defaultdict(list)
        for r in events:
            sessions[r["session"]].append(r)
        count=len(sessions)
        assert count==x["sessions"]
        origin=min(r["planned"] for r in events if r["turn"]==1)
        end=max(r["end"] for r in events)
        wall=end-origin
        assert wall/1e9==x["seconds"]
        tail=max(r["planned"] for r in events if r["turn"]==1)-origin
        total=[]
        for i,rows in sorted(sessions.items()):
            rows.sort(key=lambda t:t["turn"])
            assert [r["turn"] for r in rows]==list(range(1,len(rows)+1))
            release=rows[0]["planned"]-origin
            lag=rows[0]["begin"]-rows[0]["planned"]
            gap=sum(b["begin"]-a["end"] for a,b in zip(rows,rows[1:]))
            ttft=sum(r["first"]-r["begin"] for r in rows)
            after=sum(r["end"]-r["first"] for r in rows)
            elapsed=rows[-1]["end"]-origin
            assert release+lag+gap+ttft+after==elapsed
            total.append((elapsed,i,release,ttft,after,lag+gap,
                          len(rows),sum(r["out"] for r in rows)))
        finish,i,release,wait,gen,idle,n,k=max(total)
        assert finish==wall
        assert sum(v[-1] for v in total)==x["tokens"]
        ordered=[(e-t)/1e9 for e,_,t,*_ in total]
        yield dict(arm=x["arm"],mode=case["mode"],payload=case["status"].get("transport","full"),
                   workload=x["workload"],sessions=count,tokens=x["tokens"],seconds=x["seconds"],
                   tps=x["tps"],arrival_span_s=tail/1e9,drain_s=(wall-tail)/1e9,
                   mean_session_s=mean(ordered),median_session_s=median(ordered),
                   p95_session_s=quantile(ordered,.95),last_session=i,last_turns=n,
                   last_output=k,last_planned_s=release/1e9,last_dispatch_gaps_s=idle/1e9,
                   last_sum_ttft_s=wait/1e9,last_sum_after_first_s=gen/1e9,
                   KV_link_floor_s=x["bytes"]*8/(CFG["gbps"]*1e9))


def paired_cost(rows):
    """Matched arms for each transport control; denominators labelled explicitly."""
    for d in rows:
        if not d["arm"].startswith("cut"):
            continue
        from resident_check import DIAGNOSTICS
        [(_,ref,dyn)]=[s for s in DIAGNOSTICS if s[0]==d["arm"]]
        [p]=[x for x in rows if x["arm"]==ref]
        [q]=[x for x in rows if x["arm"]==dyn or x["arm"].startswith(dyn+"a")]
        assert p["tokens"]==d["tokens"]==q["tokens"]
        assert p["mode"]==d["mode"]=="pd" and q["mode"]=="dynamic"
        delta=p["seconds"]-q["seconds"]
        saved=p["seconds"]-d["seconds"]
        yield dict(workload=p["workload"],full=p["arm"],compact=d["arm"],dynamic=q["arm"],
                   output=p["tokens"],full_s=p["seconds"],compact_s=d["seconds"],dynamic_s=q["seconds"],
                   compact_vs_full_tps_pct=100*(d["tps"]/p["tps"]-1),
                   dynamic_vs_full_tps_pct=100*(q["tps"]/p["tps"]-1),
                   dynamic_vs_compact_tps_pct=100*(q["tps"]/d["tps"]-1),
                   dynamic_vs_compact_ttft_pct=100*(q["t2_mean_ttft_ms"]/d["t2_mean_ttft_ms"]-1),
                   dynamic_vs_compact_tpot_pct=100*(q["t2_mean_tpot_ms"]/d["t2_mean_tpot_ms"]-1),
                   dynamic_vs_compact_e2e_pct=100*(q["all_mean_e2e_ms"]/d["all_mean_e2e_ms"]-1),
                   seconds_full_minus_compact=saved,seconds_full_minus_dynamic=delta,
                   fraction_time_gap_closed=saved/delta if delta else None)


def gateway_groups(trials):
    """Median paired differences within a batch size, not a ratio of medians."""
    for n in sorted({x["n"] for x in trials}):
        for case in ("base","full","append","all"):
            group=[x for x in trials if x["n"]==n and (x["kind"]==case or case=="all")]
            assert len(group)==(15 if case=="all" else 5)
            def vals(k):
                return [x[k] for x in group]
            def diff(k):
                return [x["ride_"+k]-x["direct_"+k] for x in group]
            yield dict(n=n,kind=case,pairs=len(group),tokens=sum(vals("background_output")),
                       direct_s=sum(vals("direct_s")),ride_s=sum(vals("ride_s")),
                       direct_tps=sum(vals("background_output"))/sum(vals("direct_s")),
                       ride_tps=sum(vals("background_output"))/sum(vals("ride_s")),
                       direct_ttft_ms=median(vals("direct_ttft")),ride_ttft_ms=median(vals("ride_ttft")),
                       direct_tpot_ms=median(vals("direct_tpot")),ride_tpot_ms=median(vals("ride_tpot")),
                       median_tps_pct=median(vals("tps_change_pct")),
                       min_tps_pct=min(vals("tps_change_pct")),max_tps_pct=max(vals("tps_change_pct")),
                       median_tpot_pct=median(vals("tpot_change_pct")),
                       median_tpot_delta_ms=median(diff("tpot")),
                       median_ttft_delta_ms=median(diff("ttft")),
                       client_to_handler_ms=median(vals("client_to_handler_ms")),
                       policy_ms=median(vals("policy_ms")),outside_D_ms=median(vals("outside_D_ms")),
                       min_ttft_delta_ms=min(diff("ttft")),max_ttft_delta_ms=max(diff("ttft")))
