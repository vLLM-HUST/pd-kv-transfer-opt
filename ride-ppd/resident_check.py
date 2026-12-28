"""Independent check of the paired, always-P diagnostic on resident histories.

Requires the same model and routing as standard PD. It may never be used as
a calibration endpoint. The declared history determines the range. No other
arm's hit log is read during inference. Every actual APC result must agree.
"""
from collections import defaultdict
from pathlib import Path
import argparse
import json

from compare import accepted
from ride_ppd.common import BYTES, CFG
from ride_ppd.review import measure, matched
from ride_ppd.summarize import arm_summary, contrasts, work_by_turn
from bounds import deadlines
from validate import probe

DIAGNOSTICS = (
    ("cutpaste000","test2r001","test2r000"),
    ("cutshare000","stable1r000","stable1r002"),
)


def numerical(raw):
    runs=[]
    for arm in ("cutkv","cutlong"):
        runs.extend(probe(raw/"out"/arm,"resident_suffix"))
    assert len(runs)==26
    assert sum(x["equal"] for x in runs)==sum(x["target"] for x in runs)==832
    assert sum("wire_bytes" in x for x in runs)==16
    assert all(x.get("readback_bytes")==x.get("wire_bytes") for x in runs)
    return runs


def check(raw,arm,stamps=False):
    d=raw/"out"/arm
    p,f,m=measure(d,timestamps=stamps)
    assert m["mode"]=="pd" and m["status"]["transport"]=="resident_suffix"
    assert m["status"]["entries"]==0
    assert not any(x["local"] or x["D_loss"] or x["P_loss"] for x in f)
    assert p["size"]==BYTES*sum(x["D_ext"] for x in f)
    assert .94*CFG["gbps"]<=p["active_Gbps"]<=1.002*CFG["gbps"]
    assert p["p99_release_ms"]<=150
    loaded=sum(x["D_apc"] for x in f)
    requested=sum(x["n"] for x in f)
    assert p["size"]==(requested-loaded-len(f))*BYTES
    return p,f,m


def compare(raw,table,stamps=False):
    from reproduce import obj
    cfg=obj(raw/"platform.json")
    assert cfg==obj(raw/"resident-platform.json")
    phase=obj(raw/"phases/resident/ready.json")
    assert phase["ready"] and phase["executor"]=="local"
    assert phase["transport"]==phase["status"]["transport"]=="resident_suffix"
    assert phase["table"] is None and phase["identity"]["id"]=="ppd-resident"
    per_arm,comparison,turns,slo=[],[],[],[]
    for arm,control,dynamic in DIAGNOSTICS:
        if not (raw/"out"/arm/"done").exists():
            continue
        reduced=check(raw,arm,stamps)
        base=measure(raw/"out"/control,timestamps=stamps)
        alt=measure(accepted(raw,dynamic),table,stamps)
        assert base[2]["mode"]=="pd" and base[2]["status"].get("transport","full")=="full"
        assert alt[2]["mode"]=="dynamic"
        p,rows,m=reduced
        assert p["identity"]==phase["identity"]["configuration_sha256"]
        matched([base,reduced,alt])
        # Check that P compute and D hit histories did not move along
        # with the payload policy. Compare requests in session-turn order.
        for x,y in zip(base[1],rows,strict=True):
            assert all(x[k]==y[k] for k in ("P_apc","P_work","D_apc","D_work","D_ext"))
            assert y["D_ext"]*BYTES==y["size"]==x["size"]-(x["D_apc"]+1)*BYTES
        summary=arm_summary(*reduced)
        page=CFG["block_size"]
        for lane in (0,1):
            footprints=defaultdict(int)
            for x in rows:
                if x["lane"]==lane:
                    blocks=(x["n"]+x["out"]-1+page-1)//page
                    footprints[x["session"]]=max(footprints[x["session"]],blocks)
            name=f"D{lane}"
            available=cfg["instances"][name]["kv_tokens"]//page-1
            summary[name+"_final_blocks"]=sum(footprints.values())
            summary[name+"_usable_blocks"]=available
            assert sum(footprints.values())<=available
        per_arm.append(summary)
        for x,y,k in ((base,reduced,"full_pd_to_suffix_pd"),(reduced,alt,"suffix_pd_to_dynamic")):
            r=contrasts(x,y)
            r.update(direction=k,bytes_left=x[0]["size"],bytes_right=y[0]["size"])
            comparison.append(r)
        turns.extend(work_by_turn(rows,m))
        slo.extend(deadlines(rows,m))
    return dict(resident_runs=per_arm,resident_comparison=comparison,
                resident_by_turn=turns,resident_deadlines=slo)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--raw",type=Path,default=Path.cwd())
    ap.add_argument("--arm")
    a=ap.parse_args()
    info=numerical(a.raw)
    print("Verified",sum(x["equal"] for x in info),"tokens and",
          sum(x.get("wire_bytes",0) for x in info),"bytes")
    if a.arm:
        print(json.dumps(arm_summary(*check(a.raw,a.arm,True)),indent=2))
