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


def endpoint(port):
    return f"http://{IP}:{port}"


def event(kind, rid="", **data):
    row = dict(event=kind, inst=NAME, ns=now(), rid=rid, **data)
    name = ROOT / "logs" / f"{NAME}-{os.getpid()}.jsonl"
    with name.open("a", encoding="utf8") as f:
        f.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")
