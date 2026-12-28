"""Matched out-of-sample trials with the frozen paper policy.

Each set is independent, has a fixed order, and can be resumed at a boundary.
Only the planner is new. The implementation, client and audits are run.py.
"""
import argparse
import json
import subprocess
import sys

from ride_ppd.common import ROOT

MODES = ("pd","static","dynamic")


def campaign():
    groups=[]
    def add(stage,name,workload,qps,seed,order,offset=None):
        params=dict(workload=workload,qps=qps,seed=seed)
        if offset is not None:
            params.update(offset=offset,count=100)
        groups.append(dict(stage=stage,prefix=name,params=params,
                           modes=list(MODES[order%3:]+MODES[:order%3])))
    for j,q in enumerate([1,4,20]):
        add("primary",f"sg{q}r","share",q,42,j,0)
    for j,(kind,q) in enumerate([("small_tiny",4), ("small_long_gen",8),
                                 ("large_huge_paste",1), ("large_mid_bal",2)]):
        add("synthetic",f"test{j}r",kind,q,29001+j,j)
    for j,q in enumerate([2,6,8,10,12,16]):
        add("rates",f"sg{q}r","share",q,42,j+1,0)
    # A disjoint set of users and a fresh arrival process for each check.
    for j,q in enumerate([4,20,1]):
        add("replicate",f"repeat{q}r","share",q,43,j+2,100)
    return groups


def recorded_trials(root):
    """Include the confirmation only if its separate deployment exists.

    Keep the original plan unchanged. Repeat its ShareGPT-1 inputs from
    scratch with a new cache namespace after the HTTP connection incident.
    The suffix specifies mode, not chronological order.
    """
    cases=campaign()
    if (root/"phases/keep/ready.json").exists():
        base=next(x for x in cases if x["prefix"]=="sg1r")
        cases.append(dict(base,prefix="stable1r",stage="confirmation"))
    return cases


def accepted(root,name):
    """Resolve a retry only if each prior attempt explicitly rejected a cell."""
    d=root/"out"/name
    i=0
    while (root/"rejected"/(d.name+".json")).is_file():
        r=json.loads((root/"rejected"/(d.name+".json")).read_bytes())
        assert r["arm"]==d.name and r["accepted"] is False and r["missing"]
        assert not (d/"done").exists()
        i+=1
        d=root/"out"/(name+"a"+str(i))
    return d


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("stages",nargs="*")
    ap.add_argument("--trace",default="share.gz")
    ap.add_argument("--plan-only",action="store_true")
    args=ap.parse_args()
    experiment=campaign()
    path=ROOT/"plans"/"heldout.json"
    path.parent.mkdir(exist_ok=True)
    content=json.dumps(experiment,indent=2)+"\n"
    if path.exists():
        assert path.read_text()==content
    else:
        path.write_text(content)
    if args.plan_only:
        print(path)
        return
    if not args.stages or not set(args.stages)<={g["stage"] for g in experiment}:
        ap.error("Specify one or more of primary, synthetic, rates, replicate")
    for g in experiment:
        if g["stage"] not in args.stages:
            continue
        p=g["params"]
        if p["workload"]=="share":
            cmd=["share",g["prefix"],"--trace",args.trace,"--offset",str(p["offset"]),
                 "--count",str(p["count"]),"--rates",str(p["qps"])]
        else:
            cmd=["pair",g["prefix"],"--workload",p["workload"],"--qps",str(p["qps"])]
        cmd.extend(["--seed",str(p["seed"]),"--modes",*g["modes"]])
        if (ROOT/"pause").exists():
            print("paused before",g["prefix"])
            return
        subprocess.run([sys.executable,"-Bu", str(ROOT/"run.py"), *cmd],check=True,cwd=ROOT)


if __name__=="__main__":
    main()
