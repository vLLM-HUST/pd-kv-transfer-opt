"""Rebuild all tables from this run only. The original pilot remains intact."""
from rebuild import HERE, diagnose, report, write
from phase import analyze
import subprocess
import sys
import json
import csv

if __name__=="__main__":
    report.HERE=HERE
    report.compare()
    rows=[]
    for arm in "AB":
        path=HERE/arm
        diagnose(path)
        analyze(path)
        p=json.loads((path/"pressure.json").read_text())
        s=p["sums"]
        rows.append(dict(arm=arm,allocation_attempts_denied=p["counts"]["allocation"],
                         full_fit_s=s["check_full_s"],scheduler_s=s["scheduler_s"],
                         store_query_s=s["query_s"],load_rank0_s=s["load_rank0_s"],
                         load_rank1_s=s["load_rank1_s"],runner_s=s["runner_s"],
                         pinned=s["pinned"]/300,free=s["free"]/300,evictable=s["evictable"]/300,
                         pinned_gib_per_rank=p["pinned_gib_per_rank"],
                         ack_to_release_ms=p["ack_free_ms"]["mean"],hold_ms=p["hold_ms"]["mean"]))
    write(HERE/"blocking.csv",rows)
    with (HERE/"summary.csv").open() as f:
        summary=list(csv.DictReader(f))
    for r in summary:
        s=json.loads((HERE/r["arm"]/"pressure.json").read_text())["sums"]
        r["p_wait_nonempty_only"]=r["p_wait"]
        r["p_wait"]=s["waiting_n"]/300
    write(HERE/"summary.csv",summary)
    for script in ("exposure.py","timeline.py"):
        subprocess.run([sys.executable,str(HERE/script)],check=True)
