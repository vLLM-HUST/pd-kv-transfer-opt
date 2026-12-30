"""Build the released engine's directory and verify Equation 1 independently."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

from ppd.optimizer import ppd_decision_engine as up
from ride_ppd.evidence import read, audit
from ride_ppd.policy import digest_table


def pair(rows):
    """Preserve exogenous inputs, seeds, dependencies and affinity.

    The sampled responses may differ between deployments. Never require a
    matching response to retain a sample.
    """
    def exogenous(f):
        return [(r["session"], r["turn"], r["add"], r["added"], r["target"], r["seed"], r["lane"])
                for r in f]
    assert exogenous(rows[0]) == exogenous(rows[1])
    return sum(x["answer"] != y["answer"] for x, y in zip(*rows, strict=True))


def make(path, target, prefix):
    expected = {(a+"_"+b, q) for a in ("small", "large")
                for b in up.T2_WORKLOAD_CONFIGS for q in up.QPS_POINTS}
    records = {}
    diff = total = 0
    for i in range(0,360,2):
        rows = []
        arrivals = []
        keys = set()
        for j in (i,i+1):
            case = path/f"{prefix}{j:03d}"
            assert (case/"done").exists()
            r, e, m = read(case)
            p, f = audit(r,e,m)
            assert p == json.loads((case/"summary.json").read_bytes())
            q, w = p["qps"], p["workload"]
            label = p["config"]
            assert p["turn1"]["count"] == p["turn2"]["count"] == m["sessions"] > 0
            assert m["planned_requests"] == 2*m["sessions"]
            assert m["cell"] == i//2 and (w,q) in expected
            assert label in ("2P_2D","2P_2pD")
            assert (label,w,q) not in records
            assert p["success_rate"] > 0 and min(p["turn2"][k] for k in ("avg_ttft_ms","avg_tpot_ms"))>0
            records[label,w,q] = p
            keys.add((w,q))
            rows.append(f)
            arrivals.append([x["planned"]-m["origin"] for x in f if x["turn"]==1])
        assert len(keys)==1 and arrivals[0]==arrivals[1]
        diff+=pair(rows)
        total+=len(rows[0])
    assert len(records)==360
    for (label,w,q),p in records.items():
        d=target/label
        d.mkdir(parents=True,exist_ok=True)
        (d/f"{label}_{w}_{q}.json").write_bytes((json.dumps(p,sort_keys=True,indent=2)+"\n").encode())
    os.environ["PPD_BYPASS_THRESHOLD"]="0"
    engine=up.PPDDecisionEngine(str(target))
    assert len(engine.performance_data)==180
    wins=0
    for w,q in sorted(expected):
        a,b = (records[label,w,q]["turn2"] for label in ["2P_2D","2P_2pD"])
        score = 2 - b["avg_ttft_ms"]/a["avg_ttft_ms"] - b["avg_tpot_ms"]/a["avg_tpot_ms"]
        size,kind=w.split("_",1)
        key=(size,kind,q)
        assert abs(score-engine.performance_data[key]["score"])<1e-12
        assert engine.lookup_table[key]==(score>0)
        wins += score>0
    engine.export_lookup_table(str(target/"lookup.json"))
    info=dict(entries=len(engine.lookup_table), measured=len(engine.performance_data),
              matched_requests=total, different_generations=diff, x1=wins, table_sha256=digest_table(target))
    print(info)
    (target/"identity.json").write_text(json.dumps(info,indent=2)+"\n")


if __name__ == "__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("path",type=Path)
    ap.add_argument("target",type=Path)
    ap.add_argument("--prefix",default="grid")
    a=ap.parse_args()
    make(a.path,a.target,a.prefix)
