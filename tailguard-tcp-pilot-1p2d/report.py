"""Rebuild the two tables, pairing only identical client requests."""
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean
import attribution
import window
from window import records

HERE = Path(__file__).resolve().parent
WORKLOAD = HERE
ROLES = ("D0","D1")


def audit(root):
    for role in ("P","D"):
        for line in (root/f"{role}.sha256").read_text().splitlines():
            checksum,name=line.split()
            assert hashlib.sha256((root/name).read_bytes()).hexdigest()==checksum
    client=list(records(root/"client.jsonl.gz"))
    by_id={r["id"]:r for r in client if "id" in r}
    assert len(by_id)==len(client)-2
    warm={k for k in by_id if k.startswith("warm-")}
    assert len(warm)==32 and all(by_id[k]["state"]=="done" for k in warm)
    meta={(r["session"],r["turn"]):r for r in records(WORKLOAD/"tokens.jsonl.gz")}
    gaps=Counter()
    for s in json.loads((WORKLOAD/"intervals.json").read_bytes()):
        name=s["session"]
        keys=[("warm-" if i==s["warmup"] else "")+f"{name}-{i}"
              for i in range(s["warmup"],s["stop_exclusive"])]
        present=[k for k in keys if k in by_id]
        assert present and present==keys[:len(present)]
        for i,k in enumerate(present,s["warmup"]):
            r=by_id[k]
            t=meta[name,i]
            assert r["decode"]==s["decode"]
            assert (r["digest"],r["target_sha"])==(t["prompt_sha256"],t["target_sha256"])
            if k not in warm:
                gaps[t["prefix_tokens"]-meta[name,i-1]["prompt_tokens"]]+=1
    assert sum(gaps.values())==len(by_id)-32
    # Independently reconcile both ends of every transfer (including warmup).
    transfers=defaultdict(Counter)
    for f in root.glob("events-*.gz"):
        for e in records(f):
            if e["event"] in ("sent","received"):
                transfers[e["event"]][tuple(e[k] for k in ("rank","attention","conv","recurrent"))]+=1
    assert transfers["sent"]==transfers["received"]
    print("prefix relative to preceding prompt",gaps,"rank transfers",sum(transfers["sent"].values()))
    checks=defaultdict(list)
    for row in records(root/"feedback-D.jsonl.gz"):
        assert row["input_token_mismatches"]==0
        checks[row["request_id"]].append(row)
    for k,r in by_id.items():
        if r["state"]=="done" and r["target_tokens"]>1:
            assert sorted(x["rank"] for x in checks[k])==[0,1],(k,checks[k])
            assert all(x["input_tokens_checked"]==r["target_tokens"]-1 for x in checks[k])
    print(root.name,"D feedback",sum(x["input_tokens_checked"] for values in checks.values() for x in values))
    return by_id


def aggregate(root,cap):
    data=audit(root)
    window.summarize(root)
    attribution.join(root)
    m=json.loads((root/"metrics.json").read_bytes())
    a=json.loads((root/"attribution.json").read_bytes())
    with (root/"requests.csv").open() as stream:
        rows={r["id"]:r for r in csv.DictReader(stream)}
    def total(k):
        return sum(int(r[k]) for r in rows.values() if r.get(k))
    def avg(k):
        return a[k]["mean"] if k in a else None
    out=dict(arm=root.name,gbps=cap,drain_tokens=m["drain_tokens"],
             elapsed_s=m.get("elapsed_s"),drain_tokens_s=m.get("drain_tokens_s"),
             output_tokens=m["output_tokens"],tokens_s=m["tokens_s"],
             requests_s=m["requests_s"],submitted=len(rows),finished_window=m["finished_window"],
             **{k:m["counts"].get(k,0) for k in ("done","failed","unfinished")})
    for k in ("ttft_ms","tpot_ms","e2e_ms","first_gap_ms","input_tokens","output_lengths"):
        for q,v in m[k].items():
            out[k+"_"+q]=v
    for role in ROLES:
        out[role+"_steps_s"]=m[role]["steps_s"]
        out[role+"_batch"]=m[role]["batch"]["mean"]
        out[role+"_host_ms"]=m[role]["step_host_ms"]["mean"]
        for key,val in a["means"].items():
            if key.startswith(role):
                out[key]=val
    assert abs(sum(out[r+"_steps_s"]*out[r+"_batch"] for r in ROLES)-m["tokens_s"])<1e-6
    out.update(rate_gbps=a["rate_gbps"],utilization=a["rate_gbps"]/cap,
               payload_window_gb=a["rate_gbps"]*300/8,joined=a["joined"],
               p_wait=a["means"]["P0_wait_s"],p_busy=a["means"]["P0_busy_s"],
               p_samples_s=a["means"]["P0_samples"],p_tokens_s=a["means"]["P0_compute_tokens"])
    for k in ("bytes","p_ms","p_actual","p_to_schedule_ms","p_wait_observed_ms","p_compute_host_ms","kv_ready_ms",
              "queue_ms","lookup_get_ms","staging_rtt_ms","tcp_ms","h2d_ms","ready_to_schedule_ms"):
        out[k]=avg(k)
    for k in ("attention","recurrent","conv"):
        out[k+"_gb"]=total(k)/1e9
    for k in ("p_hbm","p_dram","d_hbm"):
        denom=sum(int(r["input"]) for r in rows.values() if r.get(k))
        out[k+"_share"]=total(k)/denom if denom else None
    out["d_dram_post_hbm_share"]=total("d_dram_blocks")/total("d_after_hbm_blocks")
    out["d_remote_post_hbm_bytes_share"]=total("bytes")/total("after_hbm_bytes")
    print(root.name,out)
    return data,rows,out


def compare():
    A,B=[aggregate(HERE/arm,cap) for arm,cap in zip("AB",(5,1))]
    with (HERE/"summary.csv").open("w",newline="") as stream:
        w=csv.DictWriter(stream,fieldnames=list(A[2]),lineterminator="\n")
        w.writeheader()
        w.writerows([A[2],B[2]])
    common=A[0].keys() & B[0].keys()
    for k in common:
        for col in ("digest","target_sha","decode","input_tokens","target_tokens"):
            assert A[0][k][col]==B[0][k][col]
    both=A[1].keys() & B[1].keys()
    keys=sorted(k for k in both if A[1][k]["state"]==B[1][k]["state"]=="done")
    out={"common":len(both),"both_completed":len(keys)}
    out["equal_payloads"]=sum(A[1][k]["bytes"]==B[1][k]["bytes"] for k in keys)
    out["first_160s_tokens_s"]={}
    for arm in "AB":
        with (HERE/arm/"seconds.csv").open() as f:
            out["first_160s_tokens_s"][arm]=sum(int(x["D0_tokens"])+int(x["D1_tokens"])
                for x in csv.DictReader(f) if int(x["second"])<160)/160
    for col in ("ttft_ms","p_ms","kv_ready_ms","queue_ms","lookup_get_ms","staging_rtt_ms",
                "tcp_ms","h2d_ms","ready_to_schedule_ms","bytes","tpot_ms"):
        subset=[k for k in keys if A[1][k].get(col) and B[1][k].get(col)]
        a,b=[mean(float(arm[1][k][col]) for k in subset) for arm in (A,B)]
        out[col]=dict(n=len(subset),A=a,B=b,delta=b-a)
    step=batch=0
    for r in ROLES:
        x,y=[arm[2][r+"_steps_s"] for arm in (A,B)]
        u,v=[arm[2][r+"_batch"] for arm in (A,B)]
        step+=(y-x)*(u+v)/2
        batch+=(v-u)*(x+y)/2
    out.update(step_effect_tokens_s=step,batch_effect_tokens_s=batch)
    assert abs(step+batch-(B[2]["tokens_s"]-A[2]["tokens_s"]))<1e-6
    (HERE/"paired.json").write_text(json.dumps(out,indent=2)+"\n")
    print(out)


if __name__=="__main__":
    compare()
