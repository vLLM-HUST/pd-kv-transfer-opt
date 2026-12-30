"""Phase-1 Poisson workload and held-out conversations, prepared before timing."""
import gzip
import hashlib
import json
from functools import lru_cache
import random
from pathlib import Path

from scripts.benchmark import comprehensive_benchmark as spec
from tokenizers import Tokenizer

from .common import CFG


@lru_cache(maxsize=1)
def tokenizer():
    return Tokenizer.from_file(str(Path(CFG["model"])/"tokenizer.json"))


def arrivals(q, seed, duration=10, limit=None):
    rng = random.Random(seed)
    a = []
    t = 0.
    while limit is None or len(a) < limit:
        t += rng.expovariate(q)
        if duration and t >= duration:
            break
        a.append(t)
    return a


def exact(n, prefix, seed, follow=False):
    # The release estimates tokens from words. Section 4.2 fixes actual
    # token counts. Keep the question style and reserve a short suffix.
    txt = spec.generate_prompt(n, prefix=prefix, seed=seed)
    ids = tokenizer().encode(("\n" if follow else "")+txt, add_special_tokens=False).ids
    if len(ids) < n:
        ids = ids[:-3]+tokenizer().encode(spec.generate_prompt(n*2, seed=seed+"fill"),
                                        add_special_tokens=False).ids+ids[-3:]
    fixed = ids[:n-3]+ids[-3:]
    assert len(fixed) == n
    return fixed


def synthetic(workload, q, seed):
    label, typ = workload.split("_", 1)
    a, b = spec.T1_CONFIGS[label], spec.T2_CONFIGS[typ]
    out = []
    for i, t in enumerate(arrivals(q, seed)):
        uid = hashlib.sha256(f"{workload}-{q}-{seed}-{i}".encode()).hexdigest()
        first = exact(a["input"], f"CONV_{uid[:8]}_T1_", uid+"_t1")
        nxt = exact(b["input"], "T2_followup_", uid+"_t2", True)
        sid = hashlib.md5(tokenizer().decode(first).encode(), usedforsecurity=False).hexdigest()
        out.append((t, sid, [(first, a["output"]), (nxt, b["output"])]))
    if not out:
        raise ValueError("No arrivals. Record the empty window and collect another observation.")
    assert len(set(x[1] for x in out)) == len(out)
    return out


def share(path, q, seed, count, offset=0):
    raw = gzip.decompress(Path(path).read_bytes())
    manifest = json.loads(Path(path).with_suffix(".manifest.json").read_bytes())
    assert manifest["trace_sha256"] == hashlib.sha256(raw).hexdigest()
    sample = json.loads(raw)[offset:offset+count]
    assert len(sample) == count
    seen = set()
    seq = []
    for i, (t, (sid, turns)) in enumerate(zip(arrivals(q, seed, None, count), sample, strict=True)):
        # Distinguish two unrelated users who start with exactly the same text.
        key = sid if sid not in seen else f"{sid}-{i}"
        seen.add(sid)
        seq.append((t, key, turns))
    return seq


def plan(seed=20261228):
    """One independently drawn window per cell, paired across both endpoints."""
    rnd = random.Random(seed)
    cells = [(a+"_"+b, q) for a in spec.T1_CONFIGS for b in spec.T2_CONFIGS for q in spec.QPS_POINTS]
    rnd.shuffle(cells)
    rows = []
    for i, (w, q) in enumerate(cells):
        s = rnd.randrange(2**31)
        # Only a nonempty Poisson window is measurable.
        skipped = []
        while not arrivals(q, s):
            skipped.append(s)
            s = rnd.randrange(2**31)
        for mode in ("pd", "static")[::(-1 if i%2 else 1)]:
            rows.append(dict(cell=i, workload=w, qps=q, seed=s, empty=skipped, mode=mode,
                             sessions=len(arrivals(q, s))))
    return rows
