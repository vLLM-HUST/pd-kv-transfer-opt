"""Stream measurement, token-exact continuation, no output forcing."""
import asyncio
from array import array
import hashlib
import json

from aiohttp import ClientSession, ClientTimeout, TCPConnector

from .common import CFG, endpoint, now

URL = endpoint(CFG["controller"])


def sig(ids):
    return hashlib.sha256(array("I", ids)).hexdigest()


def session():
    return ClientSession(connector=TCPConnector(limit=0), timeout=ClientTimeout(total=1800))


async def start(cli, arm, mode, pad=0.1):
    origin = now()+int(pad*1e9)
    async with cli.post(URL+"/begin", json=dict(arm=arm, mode=mode, origin=origin)) as r:
        r.raise_for_status()
        assert (await r.json())["arm"] == arm
    return origin


async def status(cli):
    async with cli.get(URL+"/status") as r:
        r.raise_for_status()
        return await r.json()


async def submit(cli, arm, rid, sid, turn, history, delta, y, seed, *,
                 timeout=120, temp=0.8, lane=0, local=False, audit=False, micro="",
                 salt=None, planned=None, logprobs=False, observe=None):
    ids = history + delta
    prefix = sig(history)
    req = dict(model=CFG["served"], prompt=ids, max_tokens=y, temperature=temp, seed=seed,
               ignore_eos=True, return_token_ids=True, stream=True, stream_options=dict(include_usage=True),
               cache_salt=salt or hashlib.sha256((arm+sid).encode()).hexdigest())
    if logprobs:
        req["logprobs"] = 5
    actual = []
    times = []
    usage = None
    top = None
    first_text = None
    done = expired = False
    done_at = None
    begin = now()
    deadline = begin+int(timeout*1e9)
    req["ppd"] = dict(id=rid, arm=arm, sid=sid, turn=turn, history=len(history), n=len(ids), y=y,
                      until=deadline, lane=lane, local=local, micro=micro, audit=audit)
    async with cli.post(URL+"/v1/completions", json=req) as r:
        if r.status == 504:
            assert (await r.json())["timeout"] is True
            expired = True
        else:
            r.raise_for_status()
            async for line in r.content:
                if not line.startswith(b"data:"):
                    continue
                frame = line[5:].strip()
                if frame == b"[DONE]":
                    done = True
                    done_at = now()
                    # Preserve the SSE timing boundary, but let the controller
                    # terminate the HTTP chunked body before reusing the socket.
                    trailer = await r.read()
                    assert not trailer.strip()
                    break
                part = json.loads(frame)
                assert "error" not in part
                if part.get("usage"):
                    usage = part["usage"]
                if part.get("choices"):
                    c = part["choices"][0]
                    toks = c.get("token_ids") or []
                    stamp = now()
                    if c.get("text") and first_text is None:
                        first_text = stamp
                    if logprobs and top is None and c.get("logprobs"):
                        top = c["logprobs"]["top_logprobs"][0]
                    if c.get("prompt_token_ids") is not None:
                        assert c["prompt_token_ids"] == ids
                    actual.extend(toks)
                    times.extend([stamp]*len(toks))
                    if observe is not None and toks:
                        observe(len(times))
    end = done_at if done_at is not None else now()
    if not expired:
        assert done and usage and usage["completion_tokens"] == len(actual) == y, (rid, done, usage, len(actual))
        assert usage["prompt_tokens"] == len(ids)
    # Deadlines define success. Drain an already started decode separately,
    # so it cannot contaminate the next point or release spurious followups.
    ok = not expired and end <= deadline
    row = dict(id=rid, turn=turn, n=len(ids), hist=len(history), add=len(delta),
               target=y, seed=seed, prefix=prefix, added=sig(delta), prompt=sig(ids),
               answer=sig(actual), joined=sig(ids+actual) if actual else None,
               planned=planned, begin=begin, until=deadline, end=end, expired=expired,
               ok=ok, out=len(actual), first=times[0] if times else None,
               last=times[-1] if times else None, text=first_text,
               ontime=sum(t<=deadline for t in times),
               gap=max((b-a for a, b in zip(times, times[1:])), default=0))
    return row, actual, times, top
