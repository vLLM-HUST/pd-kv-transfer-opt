"""Choose a single intact interval for each session before either arm."""
from itertools import groupby
from pathlib import Path
import gzip
import json

HERE = Path(__file__).resolve().parent


def select(s, rows):
    runs = []
    for valid, group in groupby(rows, key=lambda r: r["target_tokens"] is not None):
        part = list(group)
        if valid and len(part) >= 2:
            runs.append((part[0]["turn"], part[-1]["turn"] + 1))
    if not runs:
        raise ValueError(s["session"])
    # Choose the nearest feasible start with room for 20 successors if possible.
    room = min(21, max(b-a for a,b in runs))
    options = [(max(a, min(s["warmup"], b-room)), b) for a,b in runs if b-a >= room]
    warm, stop = min(options, key=lambda pair: (abs(pair[0]-s["warmup"]), -pair[1]))
    return dict(s, warmup=warm, first=warm+1, stop_exclusive=stop)


def generate():
    with gzip.open(HERE/"tokens.jsonl.gz") as f:
        rows = list(map(json.loads, f))
    sessions = json.loads((HERE/"sessions.json").read_bytes())
    result = []
    for s in sessions:
        group = [r for r in rows if r["session"] == s["session"]]
        assert [r["turn"] for r in group] == list(range(s["calls"]))
        selected = select(s, group)
        assert all(r["target_sha256"] for r in group[selected["warmup"]:selected["stop_exclusive"]])
        result.append(selected)
    (HERE/"intervals.json").write_text(json.dumps(result, indent=2)+"\n")
    print(len(result), sum(s["stop_exclusive"]-s["first"] for s in result),
          min(s["stop_exclusive"]-s["first"] for s in result),
          sum(a["warmup"] != b["warmup"] for a,b in zip(sessions,result)))


if __name__ == "__main__":
    generate()
