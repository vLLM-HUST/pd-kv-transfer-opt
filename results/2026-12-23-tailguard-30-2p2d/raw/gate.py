"""Fail closed before starting a capped measurement on the existing deployment.

Run this on the sender after the consumer reports a completed warm-up. Only
create the matching consumer A/<arm>.go marker after readback succeeds.
"""
import json
import os
from pathlib import Path
import sys
import time


def set_rate(root, rate):
    if rate not in (0, 1):
        raise ValueError("expected unlimited or 1 Gbps")
    p = root / "rate"
    tmp = root / f"rate.{os.getpid()}.tmp"
    with tmp.open("x") as fp:
        fp.write(str(rate))
    tmp.replace(p)
    actual = int(p.read_text())
    if actual != rate:
        raise RuntimeError("rate readback failed")
    with (root / "A/settings").open("a") as fp:
        print(time.time_ns(), (root / "mode").read_text().strip(), actual, file=fp)
    return actual


def cap(root, expected):
    sent = []
    for f in root.glob("events-*.jsonl"):
        with f.open() as inp:
            for line in inp:
                if '"queued_ns"' in line:
                    sent.append(json.loads(line))
    sent.sort(key=lambda e: e["ts_ns"])
    if len(sent) != expected:
        raise RuntimeError((len(sent), expected))
    if not all(e["rate"] == 0 and e["variant"] == "stream" for e in sent[-60:]):
        raise RuntimeError("warm-up was not unlimited")
    print("rank_receipts", len(sent), "readback", set_rate(root, 1))


if __name__ == "__main__":
    cap(Path.cwd(), int(sys.argv[1]))
