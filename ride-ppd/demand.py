"""Incremental profiling. A valid run never uses the upstream missing-cell default.

Use actual follow-up features and the observed controller QPS on the static
endpoint to propose cells. Runtime guard in Policy is authoritative. If it
rejects a key, discard that attempt, profile both endpoints and rerun with
a fresh cache namespace and the original arrival sequence.
"""
from collections import Counter
import argparse
import json
from pathlib import Path
import subprocess
import sys

from compare import campaign
from ride_ppd.common import ROOT, BYTES
from ride_ppd.review import FIRST, REST, discretize, measure


def data(path):
    return json.loads(path.read_bytes())


def conditions():
    return {c["prefix"]:c for c in campaign()}


def index(root):
    cases=data(root/"plans/grid.json")
    assert len(cases)==360
    lookup={}
    for i in range(0,len(cases),2):
        a,b=cases[i:i+2]
        for field in ("workload","qps","seed","sessions","cell"):
            assert a[field]==b[field]
        assert {a["mode"],b["mode"]}=={"pd","static"}
        key=(*a["workload"].split("_",1),a["qps"])
        assert key not in lookup and a["cell"]==i//2
        lookup[key]=i
    return lookup


def completed(root, i):
    return all((root/"out"/f"grid{j:03d}"/"done").exists() for j in (i,i+1))


def payload(case):
    h,w=case["workload"].split("_",1)
    n,y=FIRST[h]
    delta,_=REST[w]
    return BYTES*case["sessions"]*(n+(n+y+delta)*(case["mode"]=="pd"))


def from_static(root, name):
    c=conditions()[name]
    folder=root/"out"/(name+"%03d"%c["modes"].index("static"))
    p,f,m=measure(folder)
    assert m["mode"]=="static" and all(m[k]==v for k,v in c["params"].items())
    assert p["completed"]==m["planned_requests"]
    result=Counter()
    for row in f:
        if row["turn"]>1:
            size,kind,q=discretize(row["hist"],row["add"],row["target"],row["qps"])
            result["large" if size=="huge" else size,kind,q]+=1
    return result


def propose(root, sources, failed):
    lookup=index(root)
    counts=Counter()
    for source in sources:
        counts.update(from_static(root,source))
    for attempt in failed:
        proof=data(root/"rejected"/(attempt+".json"))
        assert proof["arm"]==attempt and proof["missing"] and not proof["accepted"]
        counts.update(tuple(x["key"]) for x in proof["missing"])
    wanted=sorted(lookup[k] for k in counts)
    todo=[i for i in wanted if not completed(root,i)]
    return wanted, todo, counts


def profile(pairs):
    for i in pairs:
        assert 0<=i<360 and i%2==0
        if (ROOT/"pause").exists():
            raise RuntimeError("Paused before pair %d"%i)
        if not completed(ROOT,i):
            subprocess.run([sys.executable,"-Bu","run.py","grid","grid","--lower",str(i),
                            "--upper",str(i+2)],check=True,cwd=ROOT)
        assert completed(ROOT,i)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("sources",nargs="*",choices=None)
    ap.add_argument("--failed",nargs="+",default=[])
    ap.add_argument("--plan",type=str)
    ap.add_argument("--execute",action="store_true")
    ap.add_argument("--freeze",type=Path)
    args=ap.parse_args()
    lookup=index(ROOT)
    cases=data(ROOT/"plans/grid.json")
    if args.sources or args.failed:
        wanted,todo,counts=propose(ROOT,args.sources,args.failed)
        plan=dict(sources=args.sources,failed=args.failed,needed=wanted,additional=todo,
                  cells=[dict(key=list(k),requests=n,pair=lookup[k]) for k,n in sorted(counts.items())],
                  bytes=sum(payload(cases[j]) for i in todo for j in (i,i+1)))
        print("Demand",len(wanted),"pairs, add",todo,"GB",plan["bytes"]/1e9,flush=True)
        if args.plan:
            dest=ROOT/"plans"/(args.plan+".json")
            if dest.exists():
                old=data(dest)
                assert old["sources"]==args.sources and old["failed"]==args.failed
                assert old["cells"]==plan["cells"] and set(todo)<=set(old["additional"])
            else:
                dest.write_text(json.dumps(plan,indent=2)+"\n")
        if args.execute:
            assert args.plan
            profile(todo)
    if args.freeze:
        import subset
        pairs=[i for i in lookup.values() if completed(ROOT,i)]
        assert pairs and not args.freeze.exists()
        subset.create(ROOT,args.freeze,pairs)


if __name__=="__main__":
    main()
