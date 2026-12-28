"""Check each live Dynamic choice with the untouched published PPD engine.

No model, prompts, token IDs, GPU, or NPU are needed. Restore only endpoint
JSONs observed by the respective RIDE phase. Flip every unmeasured key in
the upstream engine both ways. The action must stay the measured one.
"""
import argparse
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
import tempfile

from ppd.optimizer import ppd_decision_engine as up
from compare import accepted, recorded_trials
from ride_ppd.evidence import read
from ride_ppd.policy import digest_table
from reproduce import BASE, check_ride, obj, write_csv
from subset import create


def rebuild(raw,dest):
    # Materialise the latest set of independently replayable grid entries.
    selection=obj(raw/"plans/selection.json")
    assert not dest.exists()
    proof=create(raw,dest,selection["measured"],timestamps=False,verbose=False)
    assert proof["table_sha256"]==selection["sha256"]
    print("Restored",len(proof["keys"]),"paired measurements",proof["table_sha256"])


def replay(raw,dest):
    meta=obj(raw/"platform.json")
    engine_hash=sha256(Path(up.__file__).read_bytes().replace(b"\r\n",b"\n")).hexdigest()
    assert engine_hash==meta["upstream"]["ppd/optimizer/ppd_decision_engine.py"]
    selected=obj(raw/"plans/selection.json")["heldout"]
    receipts=check_ride(raw)
    target={}
    for case in recorded_trials(raw):
        if case["prefix"] in selected:
            name=case["prefix"]+"%03d"%case["modes"].index("dynamic")
            folder=accepted(raw,name)
            rows,es,m=read(folder)
            [version]=[v["config"] for v in es if v["event"]=="begin"]
            assert m["mode"]=="dynamic" and receipts[version]
            actions=[v for v in es if v["event"]=="route"]
            assert len(actions)==len(rows)==m["planned_requests"]
            assert all(v["event"]!="error" for v in es)
            target.setdefault(version,[]).append((folder.name,actions))
    assert sum(len(v) for v in target.values())==len(selected)
    report=[]
    detail=[]
    for phase in sorted((raw/"phases").glob("*/ready.json")):
        record=obj(phase)
        version=record["identity"]["configuration_sha256"]
        if version not in target:
            continue
        tag=phase.parent.name
        table=raw/(tag+"table")
        with tempfile.TemporaryDirectory() as path:
            folder=Path(path)
            cert=obj(table/"subset.json")
            pairs=[r["pair"] for r in cert["measured"]]
            result=create(raw,folder,pairs,timestamps=False,verbose=False)
            assert json.loads(json.dumps(result))==cert and digest_table(folder)==record["table"]
            engines=[up.PPDDecisionEngine(path,base_config="2P_2D",default_use_ppd=x,
                                         w_ttft=1.,w_tpot=1.) for x in (False,True)]
            measured=receipts[version]
            assert all(set(e.performance_data)==set(measured) for e in engines)
            unset=set(engines[0].lookup_table)-set(measured)
            assert len(unset)==180-len(measured)
            assert all(not engines[0].lookup_table[k] and engines[1].lookup_table[k] for k in unset)
            for label,requests in target.pop(version):
                used=Counter()
                os.environ["PPD_BYPASS_THRESHOLD"]="0"
                for t in requests:
                    args=(t["turn"],t["added"],t["target"],t["qps"],t["ctx"])
                    cold,hot=(e.should_use_ppd(*args) for e in engines)
                    assert cold==hot==t["local"]
                    if t["turn"]==1:
                        assert not cold
                        continue
                    key=tuple(t["key"])
                    assert key in measured and t["score"]==measured[key]
                    used[key]+=1
                # Run the upstream default short-input policy as a replay of
                # these exact features. It does not change arrivals or timing.
                os.environ.pop("PPD_BYPASS_THRESHOLD",None)
                short=changed=0
                for t in requests:
                    args=(t["turn"],t["added"],t["target"],t["qps"],t["ctx"])
                    source,alternate=(e.should_use_ppd(*args) for e in engines)
                    assert source==alternate
                    if t["turn"]==1:
                        assert not source
                        continue
                    assert source==t["default512"]==(t["added"]<512 or t["score"]>0)
                    short+=int(t["added"]<512)
                    changed+=int(source!=t["local"])
                report.append(dict(arm=label,phase=tag,entries=len(measured),flipped=len(unset),
                                   total=len(requests),followups=sum(used.values()),used=len(used),
                                   routed_D=sum(t["local"] for t in requests),missing=0,
                                   different_if_missing_P=0,different_if_missing_D=0,
                                   source_bypasses=short,source_changes=changed,
                                   engine_sha256=engine_hash,table_sha256=record["table"]))
                for key,n in sorted(used.items()):
                    [r]=[v for v in cert["measured"] if key==tuple(v["key"])]
                    detail.append(dict(arm=label,phase=tag,context=key[0],kind=key[1],qps=key[2],
                                       decisions=n,PD=r["pd"],Static=r["static"],score=r["score"],
                                       action="D" if r["score"]>0 else "P"))
    assert report and not target
    dest.mkdir(exist_ok=True,parents=True)
    write_csv(dest/"upstream.csv",report)
    write_csv(dest/"used_cells.csv",detail)
    print("Verified",sum(x["followups"] for x in report),"lookups from",len(report),
          "runs with both missing-key defaults")


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--raw",type=Path,default=BASE/"raw")
    ap.add_argument("--dest",type=Path,default=BASE/"tables")
    ap.add_argument("--restore",type=Path)
    a=ap.parse_args()
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    replay(a.raw,a.dest)
    if a.restore:
        rebuild(a.raw,a.restore)
