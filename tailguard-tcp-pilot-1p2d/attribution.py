"""Join the client, scheduler and per-rank receipts. Use host-local intervals."""
from collections import defaultdict, Counter
import csv
import json
from pathlib import Path
import sys
from window import records, stats, NS


def join(root):
    client = list(records(next(root.glob("client.jsonl*"))))
    marker, = [r for r in client if "window_start" in r]
    start = marker["window_start"]
    end = start+300*NS
    calls = [r for r in client if start<=r.get("start",0)<end]
    d_ids = {r["d_id"]:r["id"] for r in calls if "d_id" in r}
    p_ids = {r["p_id"]:r["id"] for r in calls if "p_id" in r}
    def resolve(rid,role):
        return (p_ids if role=="P0" else d_ids).get(rid.split("-0-")[0])
    groups = defaultdict(lambda:defaultdict(list))
    time_rows = {}
    for i in range(300):
        time_rows[i] = Counter({k:0 for k in ("P0_wait_s","P0_busy_s","P0_samples","P0_compute_tokens",
            "P0_post_response_inflight_tokens_s",
            "D0_kv_wait_s","D1_kv_wait_s","D0_queue_s","D1_queue_s","D0_ready_s","D1_ready_s",
            "D0_active_s","D1_active_s","D0_pending_bytes_s","D1_pending_bytes_s",
            "D0_pending_tasks_s","D1_pending_tasks_s","payload_bytes","tcp_active_s")})
    def add(lo,hi,key,scale=1):
        lo,hi=max(start,lo),min(end,hi)
        while lo<hi:
            i = (lo-start)//NS
            stop = min(start+(i+1)*NS,hi)
            time_rows[i][key] += scale*(stop-lo)/NS
            lo = stop
    events = sorted((e for path in root.glob("events-*.jsonl*") for e in records(path)),key=lambda e:e["ts_ns"])
    last = {}
    sent = []
    sockets = []
    runnable = defaultdict(list)
    pending = defaultdict(list)
    decode_times = defaultdict(list)
    for e in events:
        t = e["ts_ns"]
        kind,role = e["event"],e["instance"]
        if kind=="schedule":
            if role=="P0":
                for rid in e["waiting"]:
                    key=resolve(rid,role)
                    if key:
                        groups[key]["waiting"].append(t)
            if role in last:
                old = last[role]
                w = old["waiting"]
                if role=="P0":
                    add(old["ts_ns"],t,"P0_wait_s",len(w))
                else:
                    add(old["ts_ns"],t,role+"_queue_s",len(w))
            last[role]=e
            for rid,n in e["scheduled"].items():
                key = resolve(rid,role)
                if key:
                    groups[key][role].append((t,n))
        elif kind=="sample_step" and role=="P0":
            for rid in e["batch"]:
                key=resolve(rid,role)
                if key:
                    groups[key]["p_steps"].append((e["begin"],e["step_ns"]))
            add(e["begin"],e["step_ns"],"P0_busy_s")
            if start<=e["step_ns"]<end:
                row=time_rows[(e["step_ns"]-start)//NS]
                row["P0_samples"]+=len(e["requests"])
                row["P0_compute_tokens"]+=sum(e["batch"].values())
        elif kind=="sample_step":
            for key in e["requests"]:
                decode_times[key].append(e["step_ns"])
        elif kind=="sent":
            if start<=t<end:
                sent.append(e)
        elif "request" in e:
            key = resolve(e["request"],role)
            if key:
                groups[key][kind].append(e)
            if kind=="received":
                size=sum(e[k] for k in ("attention","conv","recurrent"))
                dt = e["received"]-e["first"]
                if dt>0:
                    add(e["first"],e["received"],"payload_bytes",size*NS/dt)
                    sockets.append((e["first"],e["received"]))
    cursor=start
    for lo,hi in sorted(sockets):
        add(max(cursor,lo),hi,"tcp_active_s")
        cursor=max(cursor,hi)
    rows = []
    for r in calls:
        g = groups[r["id"]]
        role = r["decode"]
        row = dict(id=r["id"],decode=role,state=r["state"],input=r["input_tokens"],
                   generated=len(r["tokens"]),target=r["target_tokens"])
        if g["P0"]:
            row["p_actual"]=sum(n for t,n in g["P0"])
            row["p_start_ns"]=g["P0"][0][0]
            # A preempted request can see its own partial prefill in HBM.
            # Use only the lookup that admitted the very first chunk.
            before=[e for e in g["lookup"] if e["ts_ns"]<=row["p_start_ns"]]
            if before:
                lookup=before[-1]
                row["p_hbm"]=lookup["hbm"]
                hits=[e for e in g["dram"] if lookup["ts_ns"]<=e["ts_ns"]<=row["p_start_ns"]]
                row["p_dram"]=hits[-1]["additional"] if hits else 0
                row["p_rescheduled_tokens"]=row["p_actual"]+row["p_dram"]+row["p_hbm"]-row["input"]+1
            row["p_to_schedule_ms"]=(row["p_start_ns"]-r["start"])/1e6
            row["p_wait_observed_ms"]=max(0,row["p_start_ns"]-min(g["waiting"]+[row["p_start_ns"]]))/1e6
        if g["p_steps"]:
            row["p_compute_host_ms"]=sum(b-a for a,b in g["p_steps"])/1e6
            row["p_last_step_ns"]=g["p_steps"][-1][1]
        if "p_end" in r:
            row["p_ms"]=(r["p_end"]-r["start"])/1e6
        if r["tokens"]:
            row["ttft_ms"]=(r["tokens"][0]-r["start"])/1e6
            if len(r["tokens"])>1:
                row["first_gap_ms"]=(r["tokens"][1]-r["tokens"][0])/1e6
                row["tpot_ms"]=(r["tokens"][-1]-r["tokens"][0])/1e6/(len(r["tokens"])-1)
        if r["state"]=="done":
            row["e2e_ms"]=(r["end"]-r["start"])/1e6
        if g[role] and decode_times[r["id"]]:
            add(g[role][0][0],decode_times[r["id"]][-1],role+"_active_s")
        rec = g["received"]
        if len(rec)==len(g["restored"])==len(g["queued"])==2:
            ready = max(e["ts_ns"] for e in rec)
            add(r["p_end"],ready,"P0_post_response_inflight_tokens_s",r["input_tokens"]-1)
            lo = min(e["ts_ns"] for e in g["queued"])
            add(lo,ready,role+"_kv_wait_s")
            pending[role].append((lo,ready))
            if g[role]:
                add(ready,g[role][0][0],role+"_ready_s")
                row["ready_to_schedule_ms"]=(g[role][0][0]-ready)/1e6
            if decode_times[r["id"]]:
                runnable[role].append((ready,decode_times[r["id"]][-1]))
            row["kv_ready_ms"]=(ready-lo)/1e6
            row["d_to_ready_ms"]=(ready-r["d_submit"])/1e6
            row["d_hbm"]=min(e["hbm_tokens"] for e in g["queued"])
            row["d_dram_blocks"]=sum(e["hits"] for e in g["restored"])
            row["d_after_hbm_blocks"]=sum(sum(e["logical_missing"]) for e in g["queued"])
            assert row["d_after_hbm_blocks"]==row["d_dram_blocks"]+sum(sum(e["missing"]) for e in g["restored"])
            # TP2 physical payload per attention page and per aligned GDN group.
            for e in rec:
                src=next(x for x in g["restored"] if x["rank"]==e["rank"])
                assert e["attention"]==src["missing"][0]*20971520
                assert e["conv"]==sum(src["missing"][1:])*245760
                assert e["recurrent"]==sum(src["missing"][1:])*10485760
            row["after_hbm_bytes"]=sum(e["logical_missing"][0]*20971520+
                     sum(e["logical_missing"][1:])*(245760+10485760) for e in g["queued"])
            for k in ("attention","conv","recurrent"):
                row[k]=sum(e[k] for e in rec)
            row["bytes"]=sum(row[k] for k in ("attention","conv","recurrent"))
            critical = max(rec,key=lambda e:e["ts_ns"])
            get = next(e for e in g["restored"] if e["rank"]==critical["rank"])
            row["queue_ms"]=(get["get_start"]-get["queued"])/1e6
            row["lookup_get_ms"]=(get["ts_ns"]-get["get_start"])/1e6
            row["staging_rtt_ms"]=(critical["first"]-critical["start"])/1e6
            row["tcp_ms"]=(critical["received"]-critical["first"])/1e6
            row["h2d_ms"]=(critical["ts_ns"]-critical["received"])/1e6
            for e in rec:
                task=next(x for x in g["restored"] if x["rank"]==e["rank"])
                add(task["queued"],task["get_start"],role+"_pending_tasks_s")
                add(task["queued"],task["get_start"],role+"_pending_bytes_s",sum(e[k] for k in ("attention","conv","recurrent")))
        rows.append(row)
    for role in ("D0","D1"):
        key=role+"_no_runnable_s"
        wait_key=role+"_idle_with_kv_s"
        for bucket in time_rows.values():
            bucket[key]=0
            bucket[wait_key]=0
        union=[]
        for a,b in sorted(pending[role]):
            if union and a<=union[-1][1]:
                union[-1]=(union[-1][0],max(union[-1][1],b))
            else:
                union.append((a,b))
        def idle(lo,hi):
            add(lo,hi,key)
            for a,b in union:
                add(max(lo,a),min(hi,b),wait_key)
        cursor=start
        for a,b in sorted(runnable[role]):
            if a>cursor:
                idle(cursor,a)
            cursor=max(cursor,b)
        idle(cursor,end)
    def write(name,rows):
        with (root/name).open("w",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=sorted(set().union(*(set(r) for r in rows))),lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    write("requests.csv",rows)
    write("queues.csv",[dict(r,second=i) for i,r in time_rows.items()])
    result = {k:stats([r[k] for r in rows if k in r]) for k in sorted(set().union(*(set(r) for r in rows)))
              if k not in ("id","decode","state")}
    result["means"]={k:sum(r[k] for r in time_rows.values())/300 for k in time_rows[0]}
    result["rate_gbps"]=result["means"]["payload_bytes"]*8/1e9
    result["tcp_active_gbps"]=result["rate_gbps"]/result["means"]["tcp_active_s"]
    result["seconds_gbps"]=stats([r["payload_bytes"]*8/1e9 for r in time_rows.values()])
    result["limiter_wait_ms_per_task"]=stats([e["queued_ns"]/1e6 for e in sent])
    result["p_d2h_ms_per_task"]=stats([(e["d2h_end"]-e["d2h_start"])/1e6 for e in sent])
    if (root/"p_gauges.csv").exists():
        with (root/"p_gauges.csv").open() as f:
            samples=[r for r in csv.DictReader(f) if start<=int(r["utc_s"])*NS<end]
        result["p_gauges"]={"n":len(samples),"idle_with_queue":sum(
            int(r["running"])==0 and int(r["waiting"])>0 for r in samples),
            "kv_usage_pct":stats([float(r["kv_usage_pct"]) for r in samples])}
    result["joined"]=sum("bytes" in r for r in rows)
    (root/"attribution.json").write_text(json.dumps(result,indent=2)+"\n")


if __name__=="__main__":
    join(Path(sys.argv[1]))
