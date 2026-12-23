"""Necessary payload rates if all existing D enqueue and first step times are kept."""
from collections import defaultdict
from pathlib import Path
import sys

from analyze import NS, load, payload, write


def densest(jobs, width):
    # Delaying the window start to its first included release loses no jobs.
    # For a free width, its right edge can also move to the last deadline.
    best = None
    ordered = sorted(jobs, key=lambda x:x[1])
    for lo in sorted({t for t, _, _ in ordered}):
        size = count = 0
        for release, deadline, n in ordered:
            if release < lo or (width and deadline > lo + width):
                continue
            count += 1
            size += n
            hi = lo + width if width else deadline
            candidate = (8*size/(hi-lo), size, count, lo, hi)
            if best is None or candidate > best:
                best = candidate
    return best


def bounds(c, events, arm):
    z, = [e["window_start"] for e in c if e.get("arm") == arm and "window_start" in e]
    calls = {v["d_id"]:v["id"] for v in c if v.get("id","").startswith(arm+"-") and v["start"] >= z}
    ids = set(calls.values())
    enqueued, first = {}, {}
    sizes = defaultdict(int)
    for e in events:
        i = calls.get(e.get("request", "").split("-0-")[0])
        if i and e["event"] == "queued":
            enqueued[i] = min(enqueued.get(i, e["ts_ns"]), e["ts_ns"])
        if i and e["event"] == "received":
            sizes[i] += payload(e)
        if e["event"] == "sample_step" and e["instance"].startswith("D"):
            for j in e["requests"]:
                if j in ids:
                    first[j] = min(first.get(j, e["step_ns"]), e["step_ns"])
    assert enqueued.keys() == first.keys() == sizes.keys() == ids and len(ids) == 200
    jobs = [(enqueued[i]-z, first[i]-z, sizes[i]) for i in ids]
    assert all(0 <= t < d and n > 0 for t,d,n in jobs)
    for seconds in (1,5,10,0):
        peak, size, count, lo, hi = densest(jobs, seconds*NS)
        yield dict(arm=arm, window_s=seconds or "any", start_s=lo/NS, end_s=hi/NS,
                   requests=count, bytes=size, required_Gbps=peak)


def build(root, dest, arms):
    c, events = load(root)
    write(dest / "demand.csv", [v for a in arms for v in bounds(c, events, a)])


if __name__ == "__main__":
    root = Path(sys.argv[1])
    build(root/"prior-events", root/"baseline", "H")
    build(root/"events", root/"study", "HU")
