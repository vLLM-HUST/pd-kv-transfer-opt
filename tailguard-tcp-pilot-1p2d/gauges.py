"""Extract the P service gauges without copying server logs or prompt fields."""
import csv
from datetime import datetime, timezone
from pathlib import Path
import re

for arm in ("A","B"):
    log=Path(arm)/"P0.log"
    if not log.exists():
        log=Path("P0.log")
    with (Path(arm)/"p_gauges.csv").open("w",newline="") as out:
        writer=csv.writer(out,lineterminator="\n")
        writer.writerow(["utc_s","running","waiting","kv_usage_pct"])
        for line in log.open(errors="replace"):
            match=re.search(r"INFO (\d\d-\d\d \d\d:\d\d:\d\d).*Avg prompt throughput:.*Running: (\d+) reqs, Waiting: (\d+) reqs, GPU KV cache usage: ([\d.]+)%",line)
            if match:
                dt=datetime.strptime("2026-"+match[1],"%Y-%m-%d %H:%M:%S")
                writer.writerow([int(dt.replace(tzinfo=timezone.utc).timestamp()),*match.groups()[1:]])
