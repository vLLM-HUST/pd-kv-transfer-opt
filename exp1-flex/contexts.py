"""Rebuild disjoint private W2 contexts from the same frozen ShareGPT corpus."""
import gzip
import hashlib
import json
from pathlib import Path
import sys


def build(source, tokenizer, manifest, dest):
    from tokenizers import Tokenizer
    a = json.loads(Path(manifest).read_bytes())
    assert hashlib.file_digest(open(source, "rb"), "sha256").hexdigest() == a["dataset_sha256"]
    assert hashlib.sha256(Path(tokenizer).read_bytes()).hexdigest() == a["tokenizer_sha256"]
    enc = Tokenizer.from_file(str(tokenizer))
    docs = json.loads(Path(source).read_bytes())
    # Hold out all sampled conversations. Use one contiguous, sufficiently long
    # real message for each extension. No public/system prefix or padding.
    excluded = set(a["selected_indices"])
    out = []
    blocks = set()
    for i, d in enumerate(docs):
        if i in excluded:
            continue
        for j, msg in enumerate(d.get("conversations", [])):
            value = msg.get("value")
            if not isinstance(value, str) or len(value) < 4000:
                continue
            toks = enc.encode(value, add_special_tokens=False).ids
            if len(toks) < 3072 or max(toks)>=151643:
                continue
            # Avoid headers common to independent documents.
            b = (len(toks)-3072)//2
            part = toks[b:b+3072]
            pages = {tuple(part[t:t+128]) for t in range(0,3072,128)}
            if len(pages)!=24 or pages & blocks or len(set(part))<450:
                continue
            blocks.update(pages)
            out.append([i,j,b,part])
            break
        if len(out)==25:
            break
    assert len(out)==25
    raw = json.dumps(out,separators=(",",":")).encode()
    Path(dest).write_bytes(gzip.compress(raw,mtime=0))
    print(len(blocks),hashlib.sha256(raw).hexdigest())


if __name__=="__main__":
    build(*sys.argv[1:])
