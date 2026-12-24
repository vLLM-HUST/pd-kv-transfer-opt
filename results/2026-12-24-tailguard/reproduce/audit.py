"""Independent, read-only reconstruction of TailGuard request and admission boundaries.

python -B audit.py /path/to/tailguard-tcp-pilot-1p2d /separate/output/dir
No hardware, server code, private tokens, or network access required.
"""
from pathlib import Path
from collections import Counter, defaultdict
from statistics import mean
import csv, hashlib, gzip, json, math, sys
import numpy as np
import pandas as pd

NS = 10**9
MiB = 2**20
PAGE = 2048
ATT = 20 * MiB                  # payload per full or partial attention page per rank
STATE = (31457280 + 737280) * 2  # recurrent + conv across TP2
PHYS = 21217280                # bytes per physical ID per rank, includes padding

def rows(path):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            yield json.loads(line)

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def write(df, out, file):
    if not isinstance(df,pd.DataFrame):
        df=pd.DataFrame(df)
    df.to_csv(out/(file+".csv"),index=False,lineterminator="\n",float_format="%.9g")

def files(root, arm, ident):
    folder = root/arm
    checks = []
    for side in ["P","D"]:
        for line in (folder/(side+".sha256")).read_text().splitlines():
            h,f=line.split()
            assert sha(folder/f)==h,(folder,f)
            checks.append(dict(series=ident,arm=arm,file=f,side=side,sha256=h))
    assert {i["file"] for i in checks if i["file"].startswith("events-")}=={p.name for p in folder.glob("events-*.gz")}
    return checks

def events(folder):
    for f in sorted(folder.glob("events-*.gz")):
        yield from rows(f)

def de_rid(s):
    return s.split("-0-")[0]

def weighted_quantile(samples, weights, quant):
    idx=np.argsort(samples)
    x,w=np.asarray(samples)[idx],np.asarray(weights)[idx]
    return x[np.searchsorted(np.cumsum(w),sum(w)*quant)]

def reconstruct(base, series, arm, meta, out):
    folder=base/arm
    client=list(rows(folder/"client.jsonl.gz"))
    start,=[e["window_start"] for e in client if "window_start" in e]
    stop=start+300*NS
    req={e["id"]:e for e in client if start<=e.get("start",0)<stop}
    assert len(req)==sum("start" in e and not e["id"].startswith("warm") for e in client)
    look={e[k]:i for i,e in req.items() for k in ("p_id","d_id") if k in e}
    assert len(look)==sum(k in e for e in req.values() for k in ("p_id","d_id"))
    def resolve(x): return look.get(de_rid(x))
    by=defaultdict(lambda:defaultdict(list))
    all_bytes=Counter()
    ticks,transitions,layouts=[],[],[]
    hold={}
    release={}
    send=defaultdict(list)
    sched=defaultdict(list)
    n_window=Counter()
    n_steps=Counter()
    p_runner=[]
    for e in events(folder):
        kind=e["event"]
        role=e["instance"]
        key=e.get("request","")
        i=resolve(key)
        t=e["ts_ns"]
        if kind in ["sent","received"]:
            payload=tuple(e[k] for k in ("rank","attention","recurrent","conv"))
            all_bytes[payload]+=1 if kind=="sent" else -1
        if kind=="sample_step":
            if role!="P0":
                for j in e["requests"]:
                    if j in req: by[j]["d_step"].append(e["step_ns"])
                if start<=e["step_ns"]<stop:
                    n_steps[role]+=1
                    n_window[role]+=len(e["requests"])
            else:
                p_runner.append((e["begin"],e["step_ns"]))
                for rid in e["batch"]:
                    if resolve(rid):
                        by[resolve(rid)]["runner"].append((e["begin"],e["step_ns"]))
        if role=="P0":
            if kind=="schedule":
                for rid,n in e["scheduled"].items():
                    sched[rid].append((t,n))
                    if resolve(rid): by[resolve(rid)]["schedule"].append((t,n))
            if kind=="tick" and e["begin"]<stop and t>start: ticks.append(e)
            if kind=="layout":layouts.append(e)
            if kind in ("prefill_end","release"):
                assert key
                if kind=="prefill_end":
                    assert key not in hold
                    hold[key]=e
                else:
                    assert key not in release
                    release[key]=e
                transitions.append((t,kind,key))
            if kind=="sent" and key:send[key].append(e)
        if i and kind in ("sent","queued","received","restored","lookup","dram","ack","prefill_end","release"):
            by[i][kind].append(e)
    assert not any(all_bytes.values())
    ok=[]
    for i,r in req.items():
        g=by[i]
        m=meta[i]
        assert (r["input_tokens"],r["target_tokens"],r["digest"],r["target_sha"])==(
            m["prompt_tokens"],m["target_tokens"],m["prompt_sha256"],m["target_sha256"])
        if r["state"]!="done":
            assert not r["tokens"] and not g["d_step"]
            continue
        assert len(g["d_step"])==len(r["tokens"])==r["target_tokens"]
        assert all(sorted(e["rank"] for e in g[k])==[0,1] for k in ["queued","received","restored"])
        ranks={k:sorted(g[k],key=lambda e:e["rank"]) for k in ("queued","received","restored")}
        q,recv,rest=(ranks[k] for k in ("queued","received","restored"))
        miss=[e["missing"][0] for e in rest]
        hit=[e["hits"] for e in rest]
        for j in range(2):
            assert q[j]["hbm_tokens"]==0 and q[j]["logical_missing"]==[math.ceil((r["input_tokens"]-1)/PAGE),1,1,1]
            assert rest[j]["missing"][1:]==[1,1,1]
            assert hit[j]+miss[j]==q[j]["logical_missing"][0] and recv[j]["attention"]==ATT*miss[j]
            assert (recv[j]["recurrent"],recv[j]["conv"])==(31457280,737280)
        ad=min(g["schedule"])[0]
        look_t=max(e["ts_ns"] for e in g["lookup"] if e["ts_ns"]<=ad)
        dram=max([(e["ts_ns"],e["additional"]) for e in g["dram"] if look_t<=e["ts_ns"]<=ad],default=(0,0))[1]
        assert all(e["hbm"]==0 for e in g["lookup"] if e["ts_ns"]==look_t)
        end_d=max(e["ts_ns"] for e in recv)
        early_q=min(e["ts_ns"] for e in q)
        assert r["start"]<r["p_end"]<=early_q<end_d<=r["tokens"][0]
        pivot=max(range(2),key=lambda j:recv[j]["ts_ns"])
        row=dict(series=series,arm=arm,id=i,decode=r["decode"],session=m["session"],
                 start_s=(r["start"]-start)/NS,end_s=(r["end"]-start)/NS,prompt=r["input_tokens"],
                 output=r["target_tokens"],p_hit=dram,p_work=sum(n for t,n in g["schedule"]),
                 p_first_work=r["input_tokens"]-1-dram,p_ratio=dram/r["input_tokens"],
                 p_runner_s=sum(t-b for b,t in g["runner"])/NS,
                 p_s=(r["p_end"]-r["start"])/NS,d_q_s=(early_q-r["p_end"])/NS,
                 kv_s=(end_d-early_q)/NS,post_kv_s=(r["tokens"][0]-end_d)/NS,
                 transfer_queue_s=(rest[pivot]["get_start"]-rest[pivot]["queued"])/NS,
                 tcp_s=(recv[pivot]["received"]-recv[pivot]["first"])/NS,
                 relay_interval_s=(end_d-r["p_end"])/NS, # D-side clock for both
                 ttft_s=(r["tokens"][0]-r["start"])/NS,
                 tpot_ms=(r["tokens"][-1]-r["tokens"][0])/1e6/(r["target_tokens"]-1),
                 d_hits_r0=hit[0],d_hits_r1=hit[1],attn_miss_r0=miss[0],attn_miss_r1=miss[1],
                 wire_B=STATE+ATT*sum(miss),full_B=STATE+ATT*(sum(miss)+sum(hit)),
                 d_byte_ratio=(ATT*sum(hit))/(STATE+ATT*(sum(miss)+sum(hit))),
                 prefix_tokens=m["prefix_tokens"],step_first_s=(min(g["d_step"])-start)/NS)
        assert abs(row["ttft_s"]-sum(row[k] for k in ["p_s","d_q_s","kv_s","post_kv_s"]))<1e-8
        if g["prefill_end"]:
            p,=g["prefill_end"]
            rel,=g["release"]
            ack,=g["ack"]
            pair=g["sent"]
            assert sorted(x["rank"] for x in pair)==[0,1]
            assert all(x[k]==recv[x["rank"]][k] for x in pair for k in ("attention","conv","recurrent"))
            h=p["ts_ns"]
            s1=min(e["d2h_start"] for e in pair)
            s2=max(e["d2h_start"] for e in pair)
            g2=max(e["d2h_end"] for e in pair)
            w=max(e["ts_ns"] for e in pair)
            v=rel["ts_ns"]
            assert h<=s1<=s2<=g2<=w<=ack["ts_ns"]<=v
            b=len(p["ids"])
            assert rel["returned"]==b
            row.update(blocks=b,source_s=(h-start)/NS,admit_s=(ad-start)/NS,
                       ack_s=(ack["ts_ns"]-start)/NS,free_s=(v-start)/NS,hold_s=(v-h)/NS,
                       first_get_s=(s1-h)/NS,last_get_s=(s2-h)/NS,
                       snapshot_s=(g2-h)/NS,snapshot_to_release_s=(v-g2)/NS,
                       send_to_release_s=(v-w)/NS,
                       in_flight_s=(w-min(e["send_start"] for e in pair))/NS,
                       blocked_rank_gap_s=(g2-min(e["d2h_end"] for e in pair))/NS,
                       slot_ratio=(2*PHYS*b)/row["wire_B"], # storage/bytes, no transfer amplification
                       unused_min=max(0,b-3-sum(miss)),unused_max=max(0,b-3-max(miss)))
        ok.append(row)
    data=pd.DataFrame(ok).sort_values(["start_s","id"]).reset_index(drop=True)
    ref=pd.read_csv(folder/"requests.csv")
    merged=ref[ref.state=="done"].merge(data,on="id",validate="1:1")
    assert len(merged)==len(data)
    for k,j,mult in [("p_dram","p_hit",1),("bytes","wire_B",1),("input","prompt",1),("generated","output",1),("p_actual","p_work",1),("p_ms","p_s",1000),("kv_ready_ms","kv_s",1000),("ttft_ms","ttft_s",1000),("tpot_ms_x","tpot_ms_y",1)]:
        assert np.allclose(merged[k],merged[j]*mult,rtol=0,atol=1e-5), (k,j,mult)
    censored=sum(r["state"] not in ("failed","done") for r in req.values())
    span=420 if censored else max(row["end_s"] for row in ok)
    total=sum(row["output"] for row in ok)
    win=sum(n_window.values())
    assert win==sum(start<=t<stop for i in req for t in by[i]["d_step"])
    summary=dict(series=series,arm=arm,gbps=5 if arm=="A" else 1,submitted=len(req),
                 done=len(ok),failed=sum(e["state"]=="failed" for e in req.values()),censored=censored,
                 tokens=total,elapsed_s=span,drained_tps=None if censored else total/span,
                 cutoff_tps=total/span if censored else None,window_s=300,window_tokens=win,window_tps=win/300,
                 d0_steps=n_steps["D0"],d1_steps=n_steps["D1"],d0_batch=n_window["D0"]/n_steps["D0"],
                 d1_batch=n_window["D1"]/n_steps["D1"],traffic_B=data.wire_B.sum())
    for col in ["ttft_s","tpot_ms","p_s","kv_s","wire_B"]:
        for code,quant in (("mean",None),("p50",.5),("p90",.9),("p99",.99)):
            summary[col+"_"+code]=data[col].quantile(quant) if quant else data[col].mean()
    extra=dict(folder=folder,req=req,start=start,stop=stop,hold=hold,release=release,send=send,
               transitions=sorted(transitions),ticks=sorted(ticks,key=lambda e:e["begin"]),resolve=resolve,
               sched=sched,layouts=layouts,runner=p_runner)
    return data,summary,extra

def meta_read(root):
    return {f"{m['session']}-{m['turn']}":m for m in rows(root/"tokens.jsonl.gz")}

def main():
    root,out=map(Path,sys.argv[1:3])
    out.mkdir(exist_ok=True,parents=True)
    meta=meta_read(root)
    frames=[];sums=[];checks=[];statics=[]
    for series,f in (("pilot",root),("diag",root/"diagnosis")):
        for a in "AB":
            tag=series+"_"+a
            checks.extend(files(f,a,series))
            df,s,extra=reconstruct(f,series,a,meta,out)
            frames.append(df)
            sums.append(s)
            print(tag,len(df),s["tokens"],s["elapsed_s"],s["drained_tps"],s["window_tps"],len(extra["ticks"]),flush=True)
            if extra["ticks"]:
                from physical import static
                statics.extend(static(tag,df,extra,out))
            del extra
    totals=pd.DataFrame(sums)
    write(totals,out,"actual")
    write(checks,out,"source_hashes")
    data=pd.concat(frames,ignore_index=True)
    write(data,out,"joined")
    if statics:write(statics,out,"static_tests")

if __name__=="__main__":main()