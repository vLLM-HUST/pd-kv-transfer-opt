"""Accounting bounds, not simulator outputs. Retain the measured requests.

All bounds assume uncompressed BF16, the same initial prompts, a fixed prefix
boundary and no recomputation on D except the final input position.
"""
from ride_ppd.common import BYTES,CFG
from ride_ppd.evidence import metrics


def seconds(tokens):
    return tokens * BYTES * 8 / (CFG["gbps"]*1e9)


def endpoint(pd, alternative):
    p, rows, m = pd
    q, other, n = alternative
    assert m["mode"]=="pd" and n["mode"] in ("static","dynamic")
    assert p["output"]==q["output"]
    total=p["output"]
    full=seconds(sum(x["n"] for x in rows))
    ext=seconds(sum(x["D_ext"] for x in rows))
    # Most generous native-block case: every reusable full block survives.
    ideal=seconds(sum(x["n"]-1-x["potential"] for x in rows))
    # Allow the last incomplete block of past history, up to the last
    # generated token not yet consumed, to be reusable as well.
    exact=seconds(sum(x["n"]-1-max(x["hist"]-1,0) for x in rows))
    assert 0<exact<=ideal<=ext<=full
    assert abs(p["size"]*8/1e9/CFG["gbps"]-full)<1e-7
    duration=q["duration_sec"]
    # Fixed measured TCP size on each path. This ratio omits every cost
    # other than the bottleneck link and cannot predict queuing latencies.
    first=seconds(sum(x["n"] for x in rows if x["turn"]==1))
    return dict(pd=m["arm"],alternative=n["arm"],workload=m["workload"],
                mode=n["mode"],offered=m["qps"],sessions=m["sessions"],output=total,
                pd_wall=p["duration_sec"],alternative_wall=duration,
                pd_tps=total/p["duration_sec"],alternative_tps=total/duration,
                first_turn_link_seconds=first,pd_full_seconds=full,
                pd_measured_ext_seconds=ext,pd_best_block_seconds=ideal,
                pd_exact_seconds=exact,pd_full_tps_cap=total/full,
                pd_measured_ext_tps_cap=total/ext,pd_best_block_tps_cap=total/ideal,
                pd_exact_tps_cap=total/exact,above_ext_bound=duration<ext,
                above_best_block_bound=duration<ideal,above_exact_bound=duration<exact)


def deadlines(facts,m):
    """Score the same completed streams at the paper and script thresholds.

    An indicator for elapsed time is not a simulated timeout cancellation.
    """
    thresholds=sorted({10,30,m["slo"],1800})
    for s in thresholds:
        late=[x for x in facts if x["elapsed"]>s*1000]
        ontime=len(facts)-len(late)
        sessions=m["sessions"]-len({x["session"] for x in late})
        follow=len(facts)-m["sessions"]
        late_t2=sum(x["turn"]>1 for x in late)
        yield dict(arm=m["arm"],mode=m["mode"],workload=m["workload"],
                   qps=m["qps"],threshold_sec=s,requests=len(facts),
                   ontime=ontime,ontime_pct=100*ontime/len(facts),
                   passes95=ontime>=.95*len(facts),
                   late_ttft=sum(x["ttft"]>s*1000 for x in late),
                   t1_late=len(late)-late_t2,t2_late=late_t2,
                   t2_ontime_pct=100*(follow-late_t2)/follow,
                   longest_ms=max(x["elapsed"] for x in facts),
                   complete_sessions=sessions,sessions=m["sessions"])


def outcome(pd,static,threshold=None):
    """Assess censoring sensitivity from completed requests without rerouting.

    On-time completed pairs do not reproduce the traffic after cancellations.
    """
    a,x,m=pd
    b,y,n=static
    limit=m["slo"] if threshold is None else threshold
    assert limit>0
    def t2(f):
        return [r for r in f if r["turn"]>1]
    def ontime(r):
        return r["elapsed"]<=limit*1000
    def filtered(f):
        late=set(r["session"] for r in f if not ontime(r))
        return [r for r in t2(f) if r["session"] not in late]
    def score(u,v):
        if not u or not v:
            return None
        xx,yy=metrics(u),metrics(v)
        if xx["avg_tpot_ms"]<=0 or yy["avg_tpot_ms"]<=0:
            return None
        return 2-yy["avg_ttft_ms"]/xx["avg_ttft_ms"]-yy["avg_tpot_ms"]/xx["avg_tpot_ms"]
    def text(f):
        return [{**r,"first":r["text"]} for r in t2(f) if r["text"]]
    u,v=filtered(x),filtered(y)
    shared=set(r["session"] for r in u)&set(r["session"] for r in v)
    kept=[[r for r in g if r["session"] in shared]for g in [u,v]]
    raw=score(t2(x),t2(y))
    deadline=score(u,v)
    shared_score=score(*kept)
    text_score=score(text(x),text(y))
    return dict(pd=m["arm"],static=n["arm"],workload=m["workload"],qps=m["qps"],limit_s=limit,
                sessions=m["sessions"],pd_ontime_sessions=len(u),static_ontime_sessions=len(v),
                shared_ontime_sessions=len(shared),score=raw,ontime_score=deadline,
                matched_ontime_score=shared_score,score_first_visible_text=text_score,
                ontime_changes=None if deadline is None else ((raw>0)!=(deadline>0)),
                matched_changes=None if shared_score is None else ((raw>0)!=(shared_score>0)),
                text_changes=None if text_score is None else ((raw>0)!=(text_score>0)))
