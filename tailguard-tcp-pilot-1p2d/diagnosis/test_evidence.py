"""Regression checks against the immutable A/B evidence."""
from pathlib import Path
import csv
import json
import gzip
import hashlib
import math

HERE=Path(__file__).resolve().parent


def test_receipts():
    for arm in "AB":
        root=HERE/arm
        for role in "PD":
            for row in (root/(role+".sha256")).read_text().splitlines():
                digest,name=row.split()
                assert hashlib.sha256((root/name).read_bytes()).hexdigest()==digest
        with gzip.open(root/"client.jsonl.gz") as f:
            client=list(map(json.loads,f))
        start=next(x["window_start"] for x in client if "window_start" in x)
        assert len([x for x in client if x.get("id","").startswith("warm-")])==32
        assert 300<= (client[-1]["closed"]-start)/1e9 <421
        with (root/"lifecycle.csv").open() as f:
            life=list(csv.DictReader(f))
        for r in life:
            if r["state"]=="done":
                timestamps=[int(r[k+"_ns"]) for k in ("sample","prefill_end","d2h_start",
                          "send_start","send_end","ack","release")]
                assert timestamps==sorted(timestamps)
                assert r["returned"]==r["blocks"]
        with (root/"pressure.csv").open() as f:
            seconds=list(csv.DictReader(f))
        assert len(seconds)==300
        for row in seconds:
            assert float(row["evictable"])<=float(row["free"])+1e-6
            assert float(row["free"])+float(row["pinned"])<=172.0001
        tail=json.loads((root/"tail.json").read_text())
        assert len(tail["failed_holds"])==2
        metrics=json.loads((root/"metrics.json").read_text())
        assert tail["0-300"]["tokens"]==metrics["output_tokens"]
        assert math.isclose(metrics["tokens_s"],sum(metrics[r]["steps_s"]*metrics[r]["batch"]["mean"] for r in ("D0","D1")))


def test_terminal_blockage():
    tail=json.loads((HERE/"B/tail.json").read_text())
    evidence=json.loads((HERE/"evidence.json").read_text())
    head,n=tail["trailing_denials"][0]
    assert head==[evidence["B_head"]["request"],"full",67,60,0,0] and n>0
    assert tail["210-300"]["tokens"]==tail["210-300"]["runner"]==0
    assert sum(x["blocks"] for x in tail["failed_holds"])==112
    assert abs(tail["failed_holds"][0]["stop"]-tail["failed_holds"][0]["start"]-480)<.1
