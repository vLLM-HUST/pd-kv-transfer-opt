"""Local experiment configuration. Time is CLOCK_MONOTONIC throughout."""
import json
import os
from pathlib import Path
import time

ROOT = Path(os.environ.get("ROOT", Path(__file__).resolve().parents[1]))
CFG = json.loads((ROOT / "experiment.json").read_bytes())
NAME = os.getenv("PPD_INSTANCE")
BYTES = 2 * 48 * 8 * 128 * 2
IP = "127.0.0.1"
now = time.monotonic_ns


def wire_interval(tag):
    """Token range included by the sender, half-open.

    Normal paper protocol uses the complete prompt. For the resident-prefix
    control only, assume all previously computed complete pages survive on
    the same D. Never infer residency for a different session or use a log
    from a previous run. The receiver must check the actual APC hit.
    """
    n=tag["n"]
    if "resident_history" not in tag:
        return 0,n
    hist=tag["resident_history"]
    if not 0<=hist<n:
        raise ValueError("Invalid context length")
    start=max(0,hist-1)//CFG["block_size"]*CFG["block_size"]
    if start>=n-1:
        raise ValueError("The resident-prefix control requires a nonempty suffix")
    return start,n-1


def wire_size(tag):
    start,end=wire_interval(tag)
    return (end-start)*BYTES


def endpoint(port):
    return f"http://{IP}:{port}"


def event(kind, rid="", **data):
    row = dict(event=kind, inst=NAME, ns=now(), rid=rid, **data)
    name = ROOT / "logs" / f"{NAME}-{os.getpid()}.jsonl"
    with name.open("a", encoding="utf8") as f:
        f.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")
