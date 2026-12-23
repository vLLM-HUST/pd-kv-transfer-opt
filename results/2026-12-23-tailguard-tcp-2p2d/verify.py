"""Recompute the 2P2D results from sanitized timestamps. Python standard library only."""
import csv
import gzip
import hashlib
import json
import math
import statistics as st
from bisect import bisect_left
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
NS = 10**9


def table(name):
    with (ROOT / name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def check(actual, expected):
    if not math.isclose(actual, float(expected), rel_tol=1e-9, abs_tol=1e-8):
        raise ValueError((actual, expected))


def union(intervals):
    total = end = 0
    for a, b in sorted(intervals):
        assert 0 <= a <= b
        total += max(0, b - max(end, a))
        end = max(end, b)
    return total / NS


def verify_arm(h, times, ranks):
    arm = h["arm"]
    req = {r["id"]: r for r in table("requests.csv") if r["id"].startswith(arm + "-")}
    assert len(req) == h["done"] == 200 and h["failed"] == 0
    tokens = sorted(t for i in req for t in times[i])
    end = max(int(r["end_ns"]) for r in req.values())
    check(end / NS, h["seconds"])
    check(len(tokens), h["tokens"])
    check(len(tokens) * NS / end, h["tps"])
    lane_end = defaultdict(int)
    net, ready, wait = (defaultdict(list) for _ in range(3))
    for i, r in req.items():
        start, stop = int(r["start_ns"]), int(r["end_ns"])
        assert 0 <= start <= int(r["p_end_ns"]) <= times[i][0] <= times[i][-1] <= stop
        lane_end[r["lane"]] = max(lane_end[r["lane"]], stop)
        check(len(times[i]), r["generated"])
        check((times[i][0] - start) / 1e6, r["ttft_ms"])
        parts = ranks[i]
        assert len(parts) == 2 and {e["rank"] for e in parts} == {"0", "1"}
        assert all(int(e["limit_gbps"]) == int(arm == "L") for e in parts)
        check(sum(int(e["payload_bytes"]) for e in parts), r["bytes"])
        lo = min(int(e["queued_ns"]) for e in parts)
        hi = max(int(e["ready_ns"]) for e in parts)
        check((hi - lo) / 1e6, r["kv_ready_ms"])
        role = r["decode"]
        wait[role].append((lo, hi))
        ready[role].append((hi, int(parts[0]["last_step_ns"])))
        for e in parts:
            net[role].append((int(e["header_ns"]), int(e["received_ns"])))
    assert len(lane_end) == 10
    check(min(lane_end.values()) / NS, h["first_exit"])
    for field in ("bytes", "p_actual", "p_hbm", "d_hbm", "generated"):
        check(sum(int(r[field]) for r in req.values()), h[field])
    for key, col in (("ttft", "ttft_ms"), ("kv", "kv_ready_ms")):
        check(st.mean(float(r[col]) for r in req.values()) / 1000, h[key])
    check(st.mean(int(r["p_end_ns"]) - int(r["start_ns"]) for r in req.values()) / NS, h["p"])
    active = union(net["D0"] + net["D1"])
    check(active, h["active"])
    check(h["bytes"] * 8 / NS / active, h["gbps"])
    for d in ("D0", "D1"):
        check(union(ready[d] + wait[d]) - union(ready[d]), h[d + "_wait"])
        check(union(ready[d] + net[d]) - union(ready[d]), h[d + "_rxwait"])
    lo, hi = h["lo"], h["hi"]
    n = sum(lo <= t / NS < hi for t in tokens)
    check(n, h["window_tokens"])
    check(n / (hi - lo), h["window_tps"])
    fig = json.loads((ROOT / "figures/seconds.json").read_text())[arm]
    check(fig["ns"], end)
    points = [r for r in table("figures/throughput.csv") if r["arm_H_unlimited_L_1Gbps"] == arm]
    assert len(points) == len(fig["n"]) == math.ceil(end / NS)
    for j, p in enumerate(points):
        t = min(end, (j + 1) * NS)
        left = max(0, t - 10 * NS)
        right = bisect_left(tokens, t) if t < end else len(tokens)
        count = right - bisect_left(tokens, j * NS)
        check(count, p["tokens"])
        check(count, fig["n"][j])
        check(right, p["cumulative_tokens"])
        check(t / NS, p["end_s"])
        check(round((right - bisect_left(tokens, left)) * NS / (t - left), 5), p["rolling_tps"])
    check(len(tokens) - bisect_left(tokens, end - 10 * NS), fig["final10"])
    print(f"{arm}  {len(tokens)} tokens / {end / NS:.3f} s = {h['tps']:.3f} token/s")
    return {i[2:]: r for i, r in req.items()}


def main():
    if not __debug__:
        raise RuntimeError("Run without -O to enable checks")
    for line in (ROOT / "SHA256SUMS").read_text().splitlines():
        digest, path = line.split("  ", 1)
        assert hashlib.sha256((ROOT / path).read_bytes()).hexdigest() == digest, path
    with gzip.open(ROOT / "token_times.jsonl.gz", "rt") as f:
        times = {r["id"]: r["offsets_ns"] for r in map(json.loads, f)}
    ranks = defaultdict(list)
    for row in table("ranks.csv"):
        ranks[row["id"]].append(row)
    assert len(times) == len(ranks) == 400
    h, l = json.loads((ROOT / "comparison.json").read_text())
    a, b = (verify_arm(m, times, ranks) for m in (h, l))
    assert a.keys() == b.keys()
    for key in ("input", "generated", "lane", "decode", "bytes", "p_actual", "p_hbm", "d_hbm"):
        assert all(a[i][key] == b[i][key] for i in a), key
    assert h["lo"] == l["lo"] == 5 and h["hi"] == l["hi"] == min(h["first_exit"], l["first_exit"])
    print(f"Full {l['tps']/h['tps']-1:+.2%}  Common window {l['window_tps']/h['window_tps']-1:+.2%}")
    for m in json.loads((ROOT / "short.json").read_text()):
        check(m["tokens"] / m["seconds"], m["tps"])
    for path in (ROOT / "calibration").glob("*.jsonl"):
        for row in map(json.loads, path.read_text().splitlines()):
            check(st.median(row["gbps"]), row["median"])


if __name__ == "__main__":
    main()
