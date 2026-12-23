"""Closed-loop client. Keep prompts and responses off Git."""
import asyncio
import gzip
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from array import array

import aiohttp

ROOT = Path(__file__).parent
MODEL = "qwen35-35b-a3b"


def digest(ids):
    return hashlib.sha256(array("I",ids).tobytes()).hexdigest()


def history(s):
    ids = []
    with gzip.open(ROOT/(s["session"]+".jsonl.gz")) as f:
        for row in map(json.loads,f):
            t = row["turn"]
            if t >= s["stop_exclusive"]:
                break
            ids = ids[:row["prefix_tokens"]] + row["suffix"]
            if t >= s["warmup"]:
                assert digest(ids)==row["prompt_sha256"] and digest(row["target"])==row["target_sha256"]
                yield t,ids,row["target"],row["tool_gap_s"]


def record(row):
    with open(os.environ["PILOT_LOG"],"a") as f:
        f.write(json.dumps(row,separators=(",",":"))+"\n")


async def run_one(client,name,decode,turn):
    t,ids,out,_ = turn
    rid = f"{name}-{t}"
    row = dict(id=rid,decode=decode,input_tokens=len(ids),target_tokens=len(out),
               digest=digest(ids),target_sha=digest(out),start=time.time_ns(),tokens=[])
    try:
        base = dict(model=MODEL,prompt=ids,temperature=0,ignore_eos=True,
                    return_token_ids=True,teacher_forcing_request_id=rid)
        params = dict(do_remote_decode=True,do_remote_prefill=False,remote_engine_id=None,
                      remote_block_ids=None,remote_host=None,remote_port=None)
        prefill = dict(base,max_tokens=1,min_tokens=1,stream=False,kv_transfer_params=params,
                       teacher_forcing_token_ids=out[:1])
        async with client.post("http://"+os.environ["PILOT_P_HOST"] + (":44871" if decode=="D0" else ":44872")+"/v1/completions",json=prefill) as resp:
            resp.raise_for_status()
            reply = await resp.json()
            row["p_end"] = time.time_ns()
            assert reply["choices"][0]["token_ids"] == out[:1]
            row["p_id"] = reply["id"]
            params = reply["kv_transfer_params"]
            assert params["pilot_ticket"]
        url = f"http://127.0.0.1:{45871+int(decode[1])}/v1/completions"
        payload = dict(base,max_tokens=len(out),min_tokens=len(out),stream=True,
                       teacher_forcing_token_ids=out,kv_transfer_params=params)
        row["d_submit"] = time.time_ns()
        generated = []
        async with client.post(url,json=payload) as resp:
            resp.raise_for_status()
            async for line in resp.content:
                if not line.startswith(b"data: ") or line.strip()==b"data: [DONE]":
                    continue
                msg = json.loads(line[6:])
                if "error" in msg:
                    raise RuntimeError("engine stream error")
                row["d_id"] = msg["id"]
                for choice in msg["choices"]:
                    chunk = choice.get("token_ids") or []
                    row["tokens"].extend([time.time_ns()]*len(chunk))
                    generated.extend(chunk)
        if generated != out:
            raise ValueError(("target mismatch",len(generated),len(out)))
        row["state"]="done"
        print(rid,decode,len(out),flush=True)
    except asyncio.CancelledError:
        row["state"]="unfinished"
        raise
    except Exception as exc:
        row.update(state="failed",error=type(exc).__name__)
        raise
    finally:
        row["end"]=time.time_ns()
        record(row)


async def main(mode):
    key = (ROOT/"api.key").read_text().strip()
    with open(os.environ["PILOT_LOG"],"x"):
        pass
    async with aiohttp.ClientSession(headers={"Authorization":"Bearer "+key},
                                    read_bufsize=8*1024**2,timeout=aiohttp.ClientTimeout(total=1500)) as client:
        if mode == "smoke":
            prev = None
            for turn,decode in zip(history(dict(session="check-31",warmup=3,stop_exclusive=5)),["D0","D1"]):
                if prev:
                    await asyncio.sleep(max(0,prev+turn[-1]-time.monotonic()))
                await run_one(client,"check",decode,turn)
                prev = time.monotonic()
            # Fresh cache salt forces the same prompt through full local computation.
            for t,ids,out,_ in history(dict(session="check-31",warmup=3,stop_exclusive=5)):
                reference = dict(model=MODEL,prompt=ids,temperature=0,ignore_eos=True,
                                 cache_salt=os.urandom(32).hex(),max_tokens=len(out),min_tokens=len(out),
                                 teacher_forcing_request_id=f"check-ref-{t}",
                                 teacher_forcing_token_ids=out,return_token_ids=True)
                async with client.post("http://127.0.0.1:45872/v1/completions",json=reference) as r:
                    r.raise_for_status()
                    assert (await r.json())["choices"][0]["token_ids"]==out
            return
        if mode not in ("A","B"):
            raise ValueError(mode)
        sessions = json.loads((ROOT/"intervals.json").read_bytes())
        streams = [history(s) for s in sessions]
        async def warm(s,it):
            await run_one(client,"warm-"+s["session"],s["decode"],next(it))
            return time.monotonic()
        last = await asyncio.gather(*(warm(s,it) for s,it in zip(sessions,streams)))
        start = time.monotonic()
        record(dict(arm=mode,window_start=time.time_ns()))
        async def follow(s,it,prev):
            for turn in it:
                await asyncio.sleep(max(0,prev+turn[-1]-time.monotonic()))
                if time.monotonic()>=start+300:
                    return
                await run_one(client,s["session"],s["decode"],turn)
                prev=time.monotonic()
        jobs = [asyncio.create_task(follow(*args)) for args in zip(sessions,streams,last)]
        await asyncio.sleep(max(0,start+300-time.monotonic()))
        _,pending = await asyncio.wait(jobs,timeout=max(0,start+420-time.monotonic()))
        for job in pending:
            job.cancel()
        results = await asyncio.gather(*jobs,return_exceptions=True)
        record(dict(arm=mode,closed=time.time_ns(),errors=sum(isinstance(e,Exception) for e in results)))


if __name__=="__main__":
    asyncio.run(main(sys.argv[1]))
