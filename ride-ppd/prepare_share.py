"""Prepare a private trace from ShareGPT. Publish only manifest and measurements.

Use tokenizers 0.22.2 and the deployed Qwen tokenizer.json. The answer text
determines generation length only. No answer tokens are used for inference.
"""
import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import random

from tokenizers import Tokenizer

DATA = "35f0e213ce091ed9b9af2a1f0755e9d39f9ccec34ab281cd4ca60d70f6479ba4"
TOK = "c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", type=Path)
    ap.add_argument("tokenizer", type=Path)
    ap.add_argument("dest", type=Path)
    ap.add_argument("--count", type=int, default=500)
    a = ap.parse_args()
    assert hashlib.sha256(a.tokenizer.read_bytes()).hexdigest() == TOK
    tok = Tokenizer.from_file(str(a.tokenizer))
    enc = lambda txt: tok.encode(txt, add_special_tokens=False).ids
    raw = a.dataset.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == DATA
    rows = json.loads(raw)
    del raw
    valid = []
    counts = Counter()
    for ix, entry in enumerate(rows):
        msgs = entry.get("conversations", [])
        if len(msgs) < 4:
            counts["short"] += 1
            continue
        turns = []
        total = context = 0
        for k in range(0, min(40, len(msgs)-1), 2):
            m, b = msgs[k:k+2]
            if (m.get("from"), b.get("from")) != ("human", "gpt") or not m.get("value") or not b.get("value"):
                turns = []
                break
            user = m["value"]
            n = len(enc(user))
            y = len(enc(b["value"]))
            if not (0 < n <= 2048 and 0 < y <= 2048):
                turns = []
                break
            if context+n > 8192:
                break
            txt = ("\n" if k else "")+f"User: {user}\nAssistant:"
            tokens = enc(txt)
            if total+len(tokens)+y > 8192:
                counts["model_limit"] += 1
                break
            turns.append([len(tokens), y])
            total += len(tokens)+y
            context += n+y
        if len(turns) >= 2:
            valid.append((ix, turns))
        else:
            counts["other"] += 1
        if ix and ix % 10000 == 0:
            print(ix, len(valid), flush=True)
    chosen = random.Random(42).sample(valid, a.count)
    sessions = []
    for ix, turns in chosen:
        msgs = rows[ix]["conversations"]
        sid = hashlib.md5(msgs[0]["value"].encode(), usedforsecurity=False).hexdigest()
        pairs = []
        for j, (n, y) in enumerate(turns):
            txt = ("\n" if j else "")+"User: "+msgs[2*j]["value"]+"\nAssistant:"
            tokens = enc(txt)
            assert len(tokens) == n
            pairs.append([tokens, y])
        sessions.append([sid, pairs])
    raw = json.dumps(sessions, separators=(",", ":")).encode()
    with gzip.open(a.dest, "wb") as f:
        f.write(raw)
    public = dict(dataset_sha256=DATA, tokenizer_sha256=TOK, trace_sha256=hashlib.sha256(raw).hexdigest(),
                  rows=len(rows), eligible=len(valid), counts=counts, seed=42, conversations=a.count,
                  unique=len(set(s for s,_ in sessions)), turns=sum(len(t) for _, t in sessions),
                  selected_indices=[i for i,_ in chosen])
    a.dest.with_suffix(".manifest.json").write_text(json.dumps(public, indent=2))
    del public["selected_indices"]
    print(public)


if __name__ == "__main__":
    main()
