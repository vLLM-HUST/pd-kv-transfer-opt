"""Aggregate rank-0 real model steps and client completions with a fixed cutoff."""
from collections import Counter, defaultdict
import csv
import gzip
import json
from pathlib import Path
import statistics
import sys

NS = 10**9


def stats(values):
    if not values:
        return None
    values = sorted(values)
    def quantile(p):
        index = (len(values)-1)*p
        a = int(index)
        return values[a]+(values[min(a+1,len(values)-1)]-values[a])*(index-a)
    return dict(mean=statistics.mean(values),p50=quantile(.5),p90=quantile(.9),p99=quantile(.99))


def records(path):
    with (gzip.open(path,"rt") if path.suffix==".gz" else path.open()) as f:
        yield from map(json.loads,f)


def summarize(root):
    client = list(records(next(root.glob("client.jsonl*"))))
    marker, = [r for r in client if "window_start" in r]
    start = marker["window_start"]
    end = start+300*NS
    calls = {r["id"]:r for r in client if "id" in r and start<=r["start"]<end}
    assert all(r["end"]<=end+121*NS for r in calls.values())
    complete = [r for r in calls.values() if r["state"]=="done"]
    metrics = dict(arm=marker["arm"],counts=Counter(r["state"] for r in calls.values()),
                   requests_s=sum(r["end"]<end for r in complete)/300,
                   input_tokens=stats([r["input_tokens"] for r in calls.values()]),
                   output_lengths=stats([len(r["tokens"]) for r in complete]),
                   ttft_ms=stats([(r["tokens"][0]-r["start"])/1e6 for r in calls.values() if r["tokens"]]),
                   tpot_ms=stats([(r["tokens"][-1]-r["tokens"][0])/1e6/(len(r["tokens"])-1)
                                  for r in complete if len(r["tokens"])>1]),
                   first_gap_ms=stats([(r["tokens"][1]-r["tokens"][0])/1e6 for r in calls.values()
                                       if len(r["tokens"])>1]),
                   e2e_ms=stats([(r["end"]-r["start"])/1e6 for r in complete]))
    seq = [dict(second=i,**{k:0 for k in ("D0_steps","D1_steps","D0_tokens","D1_tokens",
                                        "P_tokens","payload_bytes","D0_waiting","D1_waiting")})
           for i in range(300)]
    batches = defaultdict(list)
    durations = defaultdict(list)
    waits = defaultdict(list)
    kv = defaultdict(list)
    tokens = Counter()
    events = sorted((e for path in root.glob("events-*.jsonl*") for e in records(path)),
                    key=lambda e:e["ts_ns"])
    for e in events:
        role = e["instance"]
        kind = e["event"]
        ts = e.get("step_ns",e["ts_ns"])
        if kind=="sample_step" and role.startswith("D"):
            assert len(e["requests"])==len(e["batch"]) and all(n==1 for n in e["batch"].values())
            tokens.update(e["requests"])
        if kind=="received":
            kv[e["request"]].append(e)
        if not start<=ts<end:
            continue
        row = seq[(ts-start)//NS]
        if kind=="sample_step":
            durations[role].append((ts-e["begin"])/1e6)
            if role=="P0":
                row["P_tokens"]+=sum(e["batch"].values())
            else:
                assert all(rid in calls for rid in e["requests"])
                n = len(e["requests"])
                batches[role].append(n)
                row[role+"_steps"]+=1
                row[role+"_tokens"]+=n
        if kind=="schedule" and role.startswith("D"):
            n = sum(status=="WAITING_FOR_REMOTE_KVS" for status in e["waiting"].values())
            waits[role].append(n)
            row[role+"_waiting"]=max(row[role+"_waiting"],n)
        if kind=="received":
            row["payload_bytes"]+=sum(e[k] for k in ("attention","conv","recurrent"))
    for r in complete:
        assert tokens[r["id"]]==len(r["tokens"])==r["target_tokens"]
    for sensor in root.glob("aicore-*.jsonl*"):
        data = [e["aicore"] for e in records(sensor) if start <= e["ts_ns"] < end]
        if data:
            metrics[sensor.name.split(".")[0]] = [statistics.mean(x) for x in zip(*data)]
    metrics["output_tokens"]=sum(map(sum,batches.values()))
    metrics["tokens_s"]=metrics["output_tokens"]/300
    metrics["client_window_tokens"]=sum(start<=t<end for r in calls.values() for t in r["tokens"])
    metrics["active_sessions"]=len({r["id"].rsplit("-",1)[0] for r in calls.values()})
    metrics["finished_window"]=sum(r["end"]<end for r in complete)
    metrics["drain_tokens"]=sum(tokens[r["id"]] for r in calls.values())
    if all(r["state"] in ("done","failed") for r in calls.values()):
        metrics["elapsed_s"]=(max(r["end"] for r in calls.values())-start)/NS
        metrics["drain_tokens_s"]=metrics["drain_tokens"]/metrics["elapsed_s"]
    for role in ("D0","D1"):
        metrics[role]=dict(steps_s=len(batches[role])/300,batch=stats(batches[role]),
                           step_host_ms=stats(durations[role]),waiting_per_schedule=stats(waits[role]))
    metrics["payload_bytes_by_completion"]=sum(r["payload_bytes"] for r in seq)
    metrics["P_actual_tokens"]=sum(r["P_tokens"] for r in seq)
    metrics["P_host_ms"]=stats(durations["P0"])
    metrics["received_bytes_per_request"]=stats([sum(e[k] for e in group for k in
        ("attention","conv","recurrent")) for group in kv.values() if len(group)==2 and
        start<=max(e["ts_ns"] for e in group)<end])
    with (root/"seconds.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(seq[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(seq)
    (root/"metrics.json").write_text(json.dumps(metrics,indent=2)+"\n")
    print(json.dumps(metrics))


if __name__=="__main__":
    summarize(Path(sys.argv[1]))
