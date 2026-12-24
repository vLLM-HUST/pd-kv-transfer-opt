"""Check compressed prompt deltas and audit whether actions preserve arguments."""
import gzip
import json
import sys
from collections import Counter
from pathlib import Path

from workload import HERE, assistant, swe


def audit(cache):
    cfg = json.loads((HERE.parent / swe.SELECTION).read_bytes())
    with gzip.open(HERE / "tokens.jsonl.gz") as data:
        expected = iter(map(json.loads, data.readlines()))
    counts = Counter()
    for i, spec in enumerate(cfg["sessions"]):
        path = cache / spec["sha256"]
        assert swe.sha256(path) == spec["sha256"]
        source = json.loads(path.read_bytes())
        ids = []
        with gzip.open(cache / f"swe-{i:02d}.jsonl.gz") as stream:
            for t, row in enumerate(map(json.loads, stream)):
                ids = ids[:row["prefix_tokens"]] + row.pop("suffix")
                assert len(ids) == row["prompt_tokens"]
                assert swe.token_digest(ids) == row["prompt_sha256"]
                msg = assistant(source, t)
                action = source["trajectory"][t]["action"]
                if msg is None:
                    assert row["target_tokens"] is None and "target" not in row
                    assert not any(m.get("action") == action for m in source["history"])
                    assert source["trajectory"][t+1]["query"][-1]["content"].startswith(
                        "Your bash command contained syntax errors")
                    counts["missing"] += 1
                else:
                    target = row.pop("target")
                    assert len(target) == row["target_tokens"]
                    assert swe.token_digest(target) == row["target_sha256"]
                    counts["matched"] += 1
                    for call in msg.get("tool_calls", []):
                        fn = call["function"]
                        if fn["name"] == "bash":
                            cmd = fn["arguments"]["command"]
                            assert cmd.strip() == action
                            counts["identical" if cmd == action else "whitespace_lost"] += 1
                assert row == next(expected)
    assert next(expected, None) is None
    print(dict(counts))


if __name__ == "__main__":
    audit(Path(sys.argv[1]))
