"""Compute one row per run and matched condition. All latencies in ms."""
from statistics import mean, median

from .evidence import quantile
from .review import matched
from .common import BYTES,CFG


def count(f, test):
    return sum(bool(test(r)) for r in f)


def avg(f, name):
    return mean([x[name] for x in f if name in x] or [0])


def streams(rows,wall):
    """Clock-time concurrency visible at the client, not NPU utilisation.

    Integrate intervals from each request's first to last token by instance.
    Integral(A * B) / integral(B) weights concurrency A by the exposure time
    of all follow-up streams B. Single-token replies have zero exposure.
    """
    busy=area=exposure=exposure_count=peak=0
    for lane in (0,1):
        events=[]
        for r in rows:
            if r["lane"]!=lane or r["first"]==r["last"]:
                continue
            late=int(r["turn"]>1)
            events.extend([(r["first"],1,late),(r["last"],-1,-late)])
        active=follow=prev=0
        for t,delta,later in sorted(events):
            span=t-prev
            busy+=span*(active>0)
            area+=active*span
            exposure+=follow*span
            exposure_count+=active*follow*span
            active+=delta
            follow+=later
            assert 0<=follow<=active
            peak=max(peak,active)
            prev=t
        assert active==follow==0
    assert area==sum(r["last"]-r["first"] for r in rows)
    return dict(streams_per_D=area/(2e9*wall),streaming_time_pct=100*busy/(2e9*wall),
                streams_per_busy_D=area/busy if busy else 0,peak_streams_one_D=peak,
                streams_during_t2=exposure_count/exposure if exposure else None)


def arm_summary(p, rows, m):
    first=[x for x in rows if x["turn"]==1]
    rest=[x for x in rows if x["turn"]>1]
    remote=[x for x in rest if not x["local"]]
    ap=[x for x in rest if x["local"]]
    assert len(first) + len(rest)==len(rows) and rest
    n=p["size"]
    transfer_sec=n*8/(CFG["gbps"]*1e9)
    max_tps=p["output"]/transfer_sec
    obj=dict(arm=m["arm"],workload=m["workload"],offered=m["qps"],seed=m["seed"],
             offset=m.get("offset"),mode=m["mode"],tps=p["throughput"]["tokens_per_sec"],
             tokens=p["output"],seconds=p["duration_sec"],sessions=m["sessions"],
             first_lane0=count(first, lambda x:x["lane"]==0),requested=m["planned_requests"],
             completed=p["completed"],complete_pct=100*p["completed"]/m["planned_requests"],
             deadline_seconds=m["slo"],ontime_pct=100*p["success_rate"],
             passes95=p["success_rate"]>=.95,
             t1_late=count(first,lambda x:x["elapsed"]>m["slo"]*1000),
             t2_late=count(rest,lambda x:x["elapsed"]>m["slo"]*1000),
             t2_count=len(rest),t2_local=len(ap),t2_remote=len(remote),
             all_mean_e2e_ms=p["average"]["avg_e2e_ms"],
             all_mean_tpot_ms=p["average"]["avg_tpot_ms"],
             t1_mean_ttft_ms=p["turn1"]["avg_ttft_ms"],
             t1_mean_tpot_ms=p["turn1"]["avg_tpot_ms"],
             t2_mean_ttft_ms=p["turn2"]["avg_ttft_ms"],
             t2_mean_tpot_ms=p["turn2"]["avg_tpot_ms"],
             t2_mean_e2e_ms=p["turn2"]["avg_e2e_ms"],
             t2_p99_ttft_ms=p["turn2"]["p99_ttft_ms"],
             t2_p99_tpot_ms=p["turn2"]["p99_tpot_ms"],
             t2_p99_worst_gap_ms=p["turn2"]["p99_worst_gap_ms"],
             t2_median_ttft_ms=median(x["ttft"] for x in rest),
             t2_missing_text=count(rest,lambda x:not x["text"]),
             t2_text_lag_ms=mean([(x["text"]-x["first"])/1e6 for x in rest if x["text"]] or [0]),
             bytes=n, t1_bytes=sum(x["size"] for x in first), t2_bytes=sum(x["size"] for x in rest),
             active_Gbps=p["active_Gbps"],active_sec=p["active_sec"],both_sec=p["both_sec"],
             queued_peak_bytes=p["queued_peak_bytes"],
             ceiling_tps=max_tps,link_pct=100*transfer_sec/p["duration_sec"],
             t2_potential=sum(x["potential"] for x in rest), t2_d_apc=sum(x["D_apc"] for x in rest),
             t2_d_work=sum(x["D_work"] for x in rest), t2_p_work=sum(x.get("P_work",0) for x in rest),
             t2_d_loss=sum(x["D_loss"] for x in rest),t2_p_loss=sum(x["P_loss"] for x in remote),
             d_miss_reqs=count(rest,lambda x:x["D_loss"]>0),
             p_miss_reqs=count(remote,lambda x:x["P_loss"]>0),
             ap_added=sum(x["add"] for x in ap),ap_tail=sum(x["D_tail"] for x in ap),
             ap_loss=sum(x["D_loss"] for x in ap), ap_work=sum(x["D_work"] for x in ap),
             remote_unused_bytes=sum(x["size"]-x["D_ext"]*BYTES for x in remote),
             release_p99_ms=p["p99_release_ms"],
             release_max_ms=max(x["begin"]-x["planned"] for x in first)/1e6,
             follow_p99_ms=quantile([r["follow_gap"] for r in rest],.99),
             t2_decision_mean_us=avg(rest,"decision_us"),
             t2_decision_p99_us=quantile([r["decision_us"] for r in rest],.99),
             t2_decision_max_us=max(r["decision_us"] for r in rest),
             t2_gateway_mean_ms=avg(rest,"front_in")+avg(rest,"front_out")+avg(rest,"local_dispatch")*len(ap)/len(rest),
             t2_d_api_ms=avg(rest,"dto_first"),t2_remote_p_ms=avg(remote,"p_api"),
             t2_remote_wait_ms=avg(remote,"queue_ms"),t2_remote_rx_ms=avg(remote,"rx_ms"),
             t2_remote_stage_ms=avg(remote,"stage_ms"),t2_remote_load_ms=avg(remote,"load_ms"),
             t2_remote_handoff_ms=avg(remote,"handoff"), t2_qps_mean=avg(rest,"qps"),
             t2_below512=count(rest,lambda x:x["add"]<512),borrow=count(rest,lambda x:x["rule"]=="borrow"),
             bypass_changes=count(rest,lambda x:x.get("paper")!=x.get("source")),
             qps_bin_changes=count(rest,lambda x:x.get("rate")!=x.get("nominal_rate")),
             nominal_known=count(rest,lambda x:x.get("nominal") is not None),
             qps_action_changes=count(rest,lambda x:x.get("nominal") is not None and x["paper"]!=x["nominal"]),
             session_known=count(rest,lambda x:x.get("session_only") is not None),
             session_rate_action_changes=count(rest,lambda x:x.get("session_only") is not None
                                             and x["paper"]!=x["session_only"]))
    obj.update(streams(rows,p["duration_sec"]))
    obj["t2_concurrent_at_first_step"]=avg(rest,"D_concurrent")
    assert obj["t1_late"]+obj["t2_late"]==p["late"]
    assert obj["ap_added"]+obj["ap_tail"]+obj["ap_loss"]==obj["ap_work"]
    expected=obj["t2_gateway_mean_ms"]+obj["t2_d_api_ms"]+(
        obj["t2_remote_p_ms"]+obj["t2_remote_handoff_ms"])*len(remote)/len(rest)
    assert abs(expected-obj["t2_mean_ttft_ms"])<1e-6
    return obj


def work_by_turn(rows,m):
    """Separate history, real user additions and computed positions."""
    for k in sorted({r["turn"] for r in rows}):
        cohort=[x for x in rows if x["turn"]==k]
        for is_local in (False,True):
            g=[x for x in cohort if x["local"]==is_local]
            if not g:
                continue
            count=len(g)
            def total(field):
                return sum(x.get(field,0) for x in g)
            growth,tail,miss=total("add"),total("D_tail"),total("D_loss")
            assert total("D_work")+total("D_ext")==growth+tail+miss
            assert is_local or total("P_work")+total("P_apc")==total("n")
            tp=[(r["end"]-r["first"])/1e6/(r["out"]-1) for r in g if r["out"]>1]
            yield dict(arm=m["arm"],mode=m["mode"],turn=k,pre="D" if is_local else "P",
                       requests=count,history=total("hist"),new=total("add"),
                       output=total("out"),P_hit=total("P_apc"),P_work=total("P_work"),
                       D_hit=total("D_apc"),D_tail=tail,D_lost=miss,
                       D_received=total("D_ext"),D_work=total("D_work"),
                       sent_bytes=total("size"),ttft_ms=avg(g,"ttft"),
                       handoff_ms=avg(g,"handoff"),queue_ms=avg(g,"queue_ms"),
                       payload_ms=avg(g,"rx_ms"),tpot_ms=mean(tp) if tp else None,
                       e2e_ms=avg(g,"elapsed"),average_context=avg(g,"hist"),
                       exact_full_hits=sum(x["D_loss"]==0 and x["potential"]>0 for x in g))


def signed(a,b):
    return (b/a-1)*100


def point(a, b):
    """PD versus all-local endpoint from one Poisson window, not held-out."""
    assert a["mode"]=="pd" and b["mode"]=="static"
    p,q=a["t2_mean_ttft_ms"],b["t2_mean_ttft_ms"]
    u,v=a["t2_mean_tpot_ms"],b["t2_mean_tpot_ms"]
    score=(p-q)/p-(v-u)/u
    rate=a["offered"]
    tier="low" if rate<=2 else "mid" if rate<=8 else "10" if rate==10 else "high"
    return dict(workload=a["workload"],offered=rate,tier=tier,sessions=a["sessions"],
                pd=a["arm"],static=b["arm"],tokens=a["tokens"],pd_seconds=a["seconds"],
                static_seconds=b["seconds"],pd_tps=a["tps"],static_tps=b["tps"],
                tps_pct=signed(a["tps"],b["tps"]),pd_ttft=p,static_ttft=q,
                ttft_pct=signed(p,q),pd_tpot=u,static_tpot=v,tpot_pct=signed(u,v),
                all_tpot_pct=signed(a["all_mean_tpot_ms"],b["all_mean_tpot_ms"]),
                score=score,x=int(score>0),pd_ontime=a["ontime_pct"],static_ontime=b["ontime_pct"],
                pd_link_pct=a["link_pct"],static_link_pct=b["link_pct"],
                pd_T2_wire_GB=a["t2_bytes"]/1e9,pd_D_lost=a["t2_d_loss"],
                static_D_lost=b["t2_d_loss"],static_t1_late=b["t1_late"],static_t2_late=b["t2_late"])


def contrasts(a,b):
    match=matched([a,b])[0]
    x,y=a[0],b[0]
    diffs=dict(mode_a=a[2]["mode"],mode_b=b[2]["mode"],workload=a[2]["workload"],qps=x["qps"])
    diffs.update(match)
    diffs.update(seconds_a=x["duration_sec"],seconds_b=y["duration_sec"],
                 tps_a=x["throughput"]["tokens_per_sec"],tps_b=y["throughput"]["tokens_per_sec"],
                 tps_pct=100*match["relative_tps"], t2_ttft_pct=signed(x["turn2"]["avg_ttft_ms"],y["turn2"]["avg_ttft_ms"]),
                 t2_tpot_pct=signed(x["turn2"]["avg_tpot_ms"],y["turn2"]["avg_tpot_ms"]),
                 all_tpot_pct=signed(x["average"]["avg_tpot_ms"],y["average"]["avg_tpot_ms"]),
                 e2e_pct=signed(x["average"]["avg_e2e_ms"],y["average"]["avg_e2e_ms"]),
                 route_diffs=sum(f["local"]!=g["local"] for f,g in zip(a[1],b[1],strict=True)),
                 deadline_change_pp=(y["success_rate"]-x["success_rate"])*100)
    return diffs


def group_points(name, cells):
    return dict(group=name,n=len(cells),sessions=sum(x["sessions"] for x in cells),
                PD_tokens=sum(x["tokens"] for x in cells),Static_tokens=sum(x["tokens"] for x in cells),
                PD_seconds=sum(x["pd_seconds"] for x in cells),Static_seconds=sum(x["static_seconds"] for x in cells),
                pd_pooled_tps=sum(x["tokens"] for x in cells)/sum(x["pd_seconds"] for x in cells),
                static_pooled_tps=sum(x["tokens"] for x in cells)/sum(x["static_seconds"] for x in cells),
                mean_cell_tps_pct=avg(cells,"tps_pct"),median_cell_tps_pct=median(x["tps_pct"] for x in cells),
                mean_cell_ttft_pct=avg(cells,"ttft_pct"),mean_cell_tpot_pct=avg(cells,"tpot_pct"),
                mean_cell_all_tpot_pct=avg(cells,"all_tpot_pct"),
                static_tps_wins=count(cells,lambda x:x["tps_pct"]>0),
                static_ttft_wins=count(cells,lambda x:x["ttft_pct"]<0),
                static_tpot_wins=count(cells,lambda x:x["tpot_pct"]<0),
                static_all_tpot_wins=count(cells,lambda x:x["all_tpot_pct"]<0),
                pd_pass=count(cells,lambda x:x["pd_ontime"]>=95),
                static_pass=count(cells,lambda x:x["static_ontime"]>=95),
                route_D=sum(x["x"] for x in cells),score_min=min(x["score"] for x in cells),
                score_max=max(x["score"] for x in cells),score_near_zero=count(cells,lambda x:abs(x["score"])<.05))
