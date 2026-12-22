"""Read only assigned chips; timestamp every sample in the host clock."""
import json
from pathlib import Path
import re
import subprocess
import sys
import time

arm,node = sys.argv[1:]
expected = [1,5] if node=="180" else [0,5,6,7]
out=Path(arm)/("aicore-"+node+".jsonl")
limit=time.monotonic()+1400
with out.open("x") as stream:
    while time.monotonic()<limit and not (Path(arm)/"finished").exists():
        start=time.monotonic()
        status=subprocess.check_output(["npu-smi","info"],text=True,timeout=8)
        ids=[int(x) for x in re.findall(r"\|\s*(\d+)\s+910B2\s+",status)]
        if ids!=expected:
            raise RuntimeError(ids)
        values=[int(x) for x in re.findall(r"\|\s*0\s+\|\s*[0-9A-Fa-f:.]+\s*\|\s*(\d+)\s+",status)]
        if len(values)!=len(ids):
            raise RuntimeError("unexpected format")
        print(json.dumps(dict(ts_ns=time.time_ns(),aicore=values)),file=stream,flush=True)
        time.sleep(max(0,1+start-time.monotonic()))
