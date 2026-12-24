"""Freeze Qwen prompt and assistant token streams without publishing source text."""
import argparse
import gzip
import concurrent.futures
import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from pd_kv_transfer_opt.workloads import swe_pro_rdma as swe


def plan(cfg):
    order = list(range(32))
    random.Random(cfg["root_plan"]["seed"]).shuffle(order)
    result = []
    for slot, i in enumerate(order):
        spec = cfg["sessions"][i]
        phase = slot % 3
        warm = (spec["calls"] - 2) * phase * 2 // 5
        result.append(dict(session=f"swe-{i:02d}", task=spec["task"], sha256=spec["sha256"],
                           decode=f"D{slot % 2}", phase=["early", "middle", "late"][phase],
                           warmup=warm, first=warm + 1, calls=spec["calls"]))
    return result


def assistant(source, i):
    steps = source["trajectory"]
    step = steps[i]
    following = steps[i+1]["query"] if i+1 < len(steps) else source["history"]
    msg = next(m for m in reversed(following) if m["role"] == "assistant")
    if ((msg.get("action") or "") != step["action"] or
            (msg.get("content") or "") != step["response"] or
            (step["action"] and not msg.get("tool_calls"))):
        return None
    return next(swe.visible_messages([msg]))


def freeze(cache, tokenizer_dir):
    cfg = json.loads((HERE.parent / swe.SELECTION).read_bytes())
    sessions = plan(cfg)
    (HERE / "sessions.json").write_text(json.dumps(sessions, indent=2)+"\n")
    cache.mkdir(parents=True, exist_ok=True)
    renderer = swe.chat_renderer(tokenizer_dir, cfg)
    tokenizer, template, _ = renderer
    tools = swe.tool_schemas(cfg)
    stub = [{"role": "user", "content": "x"}]
    prefix = template.render(messages=stub, add_generation_prompt=True, enable_thinking=True)
    records = []
    def process(pair):
        i, spec = pair
        records = []
        sid = f"swe-{i:02d}"
        path = cache / spec["sha256"]
        if not path.exists():
            path.write_bytes(swe.fetch(cfg["source_base"] + swe.quote(spec["source_key"]), spec["sha256"]))
        if swe.sha256(path) != spec["sha256"]:
            raise ValueError(sid)
        source = json.loads(path.read_bytes())
        rows, _ = swe.session_inputs(dict(spec, source_key=path.name),
                                     dict(cfg, source_base=cache.resolve().as_uri()+"/"), tools, renderer)
        with gzip.open(cache / f"{sid}.jsonl.gz", "wt", encoding="utf8") as out:
            for t, row in enumerate(rows):
                msg = assistant(source, t)
                if msg is None:
                    records.append(dict(session=sid, **{k:v for k,v in row.items() if k!="suffix"},
                                        target_tokens=None, target_sha256=None,
                                        action_chars=len(source["trajectory"][t]["action"]),
                                        error="assistant_mismatch"))
                    out.write(json.dumps(dict(records[-1], suffix=row["suffix"]))+"\n")
                    continue
                rendered = template.render(messages=stub+[msg], add_generation_prompt=False, enable_thinking=True)
                if not rendered.startswith(prefix) or not rendered.endswith("<|im_end|>\n"):
                    raise ValueError((sid, t, "assistant boundary"))
                ids = tokenizer.encode(rendered[len(prefix):-1], add_special_tokens=False).ids
                if len(ids) < 2 or row["prompt_tokens"]+len(ids) > cfg["context_tokens"]:
                    raise ValueError((sid, t, "context"))
                meta = dict(session=sid, **{k:v for k,v in row.items() if k!="suffix"},
                            target_tokens=len(ids), target_sha256=swe.token_digest(ids))
                records.append(meta)
                out.write(json.dumps(dict(meta, suffix=row["suffix"], target=ids))+"\n")
        print(sid, len(rows), flush=True)
        return records
    with concurrent.futures.ThreadPoolExecutor(3) as pool:
        for group in pool.map(process, enumerate(cfg["sessions"])):
            records.extend(group)
    if len(records) != cfg["calls"]:
        raise ValueError("missing calls")
    with gzip.GzipFile(str(HERE / "tokens.jsonl.gz"), "wb", mtime=0) as out:
        for meta in records:
            out.write((json.dumps(meta, separators=(",", ":"))+"\n").encode())


    if any(row["target_tokens"] is None for row in records):
        print("Some targets are missing. Run intervals.py to select intact segments before replay.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("cache", type=Path)
    parser.add_argument("tokenizer", type=Path)
    args = parser.parse_args()
    freeze(args.cache, args.tokenizer)
