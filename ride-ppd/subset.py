"""Build a guarded real deployment table from selected, complete pairs.

Both endpoints must have the same ten-second arrivals and the registered
conditions. Policy refuses any lookup outside the frozen measured table.
"""
import argparse
import json
import math
from pathlib import Path


from ppd.optimizer import ppd_decision_engine as up

from compare import accepted
from ride_ppd.common import ROOT
from ride_ppd.policy import digest_table
from ride_ppd.review import measure,matched
from ride_ppd.summarize import arm_summary,point


def create(root,dest,indices,*,timestamps=True,verbose=True):
    plan=json.loads((root/"plans/grid.json").read_bytes())
    entries={}
    cert=[]
    base=root/"out"
    for i in sorted(set(indices)):
        assert i%2==0 and 0<=i<360
        arms={}
        for j in (i,i+1):
            name=f"grid{j:03d}"
            result=measure(base/name,timestamps=timestamps)
            p,f,m=result
            assert all(m[k]==v for k,v in plan[j].items())
            assert m["status"].get("transport","full")=="full"
            assert p["success_rate"]>0 and .94<=p["active_Gbps"]<=1.002
            assert p["p99_release_ms"]<=150
            arms[m["mode"]]=result
        a,b=arms["pd"],arms["static"]
        matched([a,b])
        item=point(arm_summary(*a),arm_summary(*b))
        key=(*item["workload"].split("_",1),item["offered"])
        assert key not in entries and math.isfinite(item["score"])
        entries[key]=item["score"]
        cert.append(dict(pair=i,pd=a[2]["arm"],static=b[2]["arm"],key=key,score=item["score"]))
        for p,_,m in (a,b):
            label=p["config"]
            d=dest/label
            d.mkdir(parents=True,exist_ok=True)
            f=d/f'{label}_{p["workload"]}_{p["qps"]}.json'
            actual=json.loads((base/m["arm"]/"summary.json").read_bytes())
            blob=(json.dumps(actual,sort_keys=True,indent=2)+"\n").encode()
            assert not f.exists() or f.read_bytes()==blob
            f.write_bytes(blob)
    engine=up.PPDDecisionEngine(str(dest))
    assert entries and set(engine.performance_data)==set(entries)
    for key,score in entries.items():
        assert abs(score-engine.performance_data[key]["score"])<1e-12
    data=dict(keys=list(entries),measured=cert,table_sha256=digest_table(dest))
    (dest/"subset.json").write_text(json.dumps(data,indent=2)+"\n")
    if verbose:
        print("Measured pairs",len(cert),"sha256",data["table_sha256"],flush=True)
    return data


def review(root,dest,group):
    config=json.loads((dest/"subset.json").read_bytes())
    table={tuple(x["key"]):x["score"] for x in config["measured"]}
    arms={}
    for j in range(3):
        r=measure(accepted(root,f"{group}{j:03d}"),table,timestamps=True)
        p,f,m=r
        if m["mode"]=="dynamic":
            assert len(table)==m["status"]["entries"]
        arms[m["mode"]]=r
        x=arm_summary(*r)
        print(m["mode"],{k:round(x[k],4) for k in ("sessions","completed","tps","tokens",
              "seconds","t2_mean_ttft_ms","t2_mean_tpot_ms","ontime_pct","t2_count","t2_local",
              "t2_remote_wait_ms","ap_loss","bytes","active_Gbps")})
        if m["mode"]=="dynamic":
            print("used",sorted(set((v["cls"],v["kind"],v["rate"])for v in f if v["turn"]>1)))
    print(matched([arms[k]for k in ("pd","static","dynamic")]))
    print("audited",group)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("table",type=Path)
    parser.add_argument("--pairs",nargs="+",type=int)
    parser.add_argument("--check")
    args=parser.parse_args()
    if args.check:
        review(ROOT,args.table,args.check)
    else:
        assert args.pairs
        create(ROOT,args.table,args.pairs)
