"""Regenerate the non-model side of every benchmark request, offline.

Requires the pinned tokenizer, ShareGPT trace and upstream checkout. No
prompts, IDs, text or reference answers are written. PYTHONHASHSEED must
match the RIDE process to independently reconstruct assignment to both pairs.
"""
import argparse
from array import array
from hashlib import sha256
import json
import os
from pathlib import Path

from ride_ppd.common import CFG
from ride_ppd.evidence import read
from reproduce import BASE, write_csv


def verify(raw,model,trace):
    from ride_ppd import workload
    receipt=json.loads((raw/"platform.json").read_bytes())
    assert os.environ.get("PYTHONHASHSEED")==str(CFG["seed"])
    assert sha256((model/"tokenizer.json").read_bytes()).hexdigest()==receipt["model_hashes"]["tokenizer.json"]
    CFG["model"]=str(model)
    assert json.loads(trace.with_suffix(".manifest.json").read_bytes())==json.loads(
        (raw/"share.manifest.json").read_bytes())
    upstream=Path(workload.spec.__file__)
    assert sha256(upstream.read_bytes().replace(b"\r\n",b"\n")).hexdigest()==receipt[
        "upstream"]["scripts/benchmark/comprehensive_benchmark.py"]
    results=[]
    # Distinguish integer and float rates, whose literal representations
    # enter the upstream synthetic conversation seed via our workload.py.
    cached={}
    for folder in sorted((raw/"out").iterdir()):
        if not (folder/"summary.json").is_file() or not (folder/"done").is_file():
            continue
        rows,events,m=read(folder)
        if "planned_requests" not in m:
            continue
        key=tuple(repr(m.get(k)) for k in ("workload","qps","seed","count","offset"))
        if key not in cached:
            if m["workload"]=="share":
                seq=workload.share(trace,m["qps"],m["seed"],m["count"],m["offset"])
            else:
                seq=workload.synthetic(m["workload"],m["qps"],m["seed"])
            sigs={}
            for i,(arrival,sid,turns) in enumerate(seq):
                for j,(ids,y) in enumerate(turns,1):
                    sigs[i,j]=(sha256(array("I",ids)).hexdigest(),len(ids),y,hash(sid)%2)
            cached[key]=sigs
        wanted=cached[key]
        routes={r["rid"]:r for r in events if r["event"]=="route"}
        assert len(wanted)==len(rows)==m["planned_requests"]==len(routes)
        for row in rows:
            seen=(row["added"],row["add"],row["out"],routes[row["id"]]["lane"])
            assert wanted[row["session"],row["turn"]]==seen,(folder.name,row["id"])
        results.append(dict(arm=folder.name,sessions=m["sessions"],verified_user_inputs=len(rows),
                            verified_generation_budgets=len(rows),verified_assignments=len(routes)))
    return results


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--raw",type=Path,default=BASE/"raw")
    ap.add_argument("--dest",type=Path,default=BASE/"tables")
    ap.add_argument("--model",type=Path,required=True)
    ap.add_argument("--trace",type=Path,required=True)
    a=ap.parse_args()
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    matches=verify(a.raw,a.model,a.trace)
    assert matches
    print("Regenerated",sum(r["verified_user_inputs"] for r in matches),"inputs from",len(matches),"arms")
    a.dest.mkdir(parents=True,exist_ok=True)
    write_csv(a.dest/"input_checks.csv",matches)
