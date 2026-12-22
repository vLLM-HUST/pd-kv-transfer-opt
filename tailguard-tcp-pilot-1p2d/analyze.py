"""Recompute the preflight summary. Missing service measurements stay blank."""
import csv
import gzip
import json
from collections import Counter
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent


def load(name):
    return json.loads((HERE / name).read_bytes())


def main():
    plan = load("plan.json")
    env = load("environment.json")
    probes = load("tcp-probe.json")
    sessions = load("sessions.json")
    cfg = load("../configs/swe-pro-rdma-32.json")
    assert [r["target_gbps"] for r in probes] == plan["aggregate_gbps_in_order"] == [5, 1]
    assert len({s["task"] for s in sessions}) == 32
    assert Counter(s["decode"] for s in sessions) == {"D0": 16, "D1": 16}
    for host, pool in plan["pools"].items():
        ids = sum((plan["instances"][k] for k in pool["members"]), [])
        assert sorted(ids) == env[host]["physical_ids"]
        assert len(ids) * pool["per_rank_gib"] == pool["total_gib"] == 256
    with gzip.open(HERE / "tokens.jsonl.gz") as f:
        rows = [json.loads(line) for line in f]
    assert len(rows) == cfg["calls"]
    missing = [r for r in rows if r["target_tokens"] is None]
    affected = set()
    after = []
    for s in sessions:
        group = [r for r in rows if r["session"] == s["session"]]
        assert [r["turn"] for r in group] == list(range(s["calls"]))
        assert cfg["sessions"][int(s["session"][-2:])]["sha256"] == s["sha256"]
        assert s["first"] == s["warmup"] + 1 < len(group)
        for r in group[s["warmup"]:]:
            if r["target_tokens"] is None:
                affected.add(s["session"])
                after.append(r)
    print("calls, unresolved, at/after warmup, sessions affected:", len(rows), len(missing),
          len(after), len(affected))
    print("max prompt, max verified target:", max(r["prompt_tokens"] for r in rows),
          max(r["target_tokens"] or 0 for r in rows))
    print("warmup unresolved:", [s["session"] for s in sessions if any(
        r["session"] == s["session"] and r["turn"] == s["warmup"] for r in missing)])
    with (HERE / "summary.csv").open("w", newline="", encoding="utf8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["arm","target_gbps","probe_bytes","probe_gbps","raw_p50_ms",
                         "app_p50_ms","service_status","output_tokens","window_s","tokens_s",
                         "ttft_mean_ms","decode_batch_mean"])
        for arm, r in zip("AB", probes):
            bps = r["payload_bytes"] * 8 / r["elapsed_s"] / 1e9
            assert abs(bps - r["payload_gbps"]) < 1e-8 and r["flows"] == 4
            writer.writerow([arm,r["target_gbps"],r["payload_bytes"],round(bps,6),
                             round(median(r["raw_ms"]),6),round(median(r["application_rtt_ms"]),6),
                             "not_started",None,None,None,None,None])


if __name__ == "__main__":
    main()
