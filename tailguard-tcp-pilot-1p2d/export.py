"""Export only measured events and TF counters from the named arm."""
from pathlib import Path
import gzip
import hashlib
import json
import re
import sys

arm = sys.argv[1]
assert arm in ("A","B")
root=Path(arm)
assert (root/"ready").is_file()
out=root/"export"
out.mkdir(exist_ok=True)
paths = list(root.glob("events-*.jsonl"))
source = root if paths else Path(".")
paths = list(source.glob("events-*.jsonl"))
assert paths
paths.extend(root.glob("aicore-*.jsonl"))
if (root/"client.jsonl").exists():
    assert (root/"finished").exists()
    paths.append(root/"client.jsonl")
for path in paths:
    with path.open("rb") as f, gzip.GzipFile(str(out/(path.name+".gz")),"wb",mtime=0,compresslevel=4) as dest:
        for line in f:
            obj = json.loads(line)
            if obj.get("event") == "before_force":
                raise ValueError("diagnostic in formal run")
            dest.write(line)
role = "D" if (root/"client.jsonl").exists() else "P"
with gzip.GzipFile(str(out/f"feedback-{role}.jsonl.gz"),"wb",mtime=0) as f:
    for log in source.glob(role+"?.log"):
        for line in log.open(errors="replace"):
            if "ROUND4_TF_INPUT_CHECK {" in line:
                row=json.loads(line.split("ROUND4_TF_INPUT_CHECK ")[1])
                row["instance"]=log.stem
                rank = re.search(r"Worker_TP(\d+)",line)
                row["rank"]=int(rank[1]) if rank else None
                f.write((json.dumps(row)+"\n").encode())
with (out/f"{role}.sha256").open("w") as f:
    for p in sorted(out.glob("*.gz")):
        f.write(hashlib.sha256(p.read_bytes()).hexdigest()+"  "+p.name+"\n")
print(sum(p.stat().st_size for p in out.glob("*.gz")))
