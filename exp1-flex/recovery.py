"""Rare synchronous fill after APC loss. It uses the same producer and limiter."""
import json
from urllib.request import Request, urlopen
from .common import BYTES, CFG, endpoint, event, now
from .wire import handoff
import asyncio


def refill(x, start, stop, load):
    # By the time the worker has its allocated pages, D's APC hit is pinned.
    # One extra prompt position on P produces exactly [start,stop) on the wire.
    from .connector import proof
    tokens, salt=x["refill"]
    assert len(tokens)==stop+1 and 0<=start<stop
    rid=x["id"]+"-fill"
    tag=dict(id=rid,n=len(tokens),wire=True,proof=proof(tokens),
             resident_history=start+1 if start else 0,audit=x["audit"])
    msg=dict(model=CFG["served"],prompt=tokens,max_tokens=1,temperature=0,
             ignore_eos=True,stream=False,cache_salt=salt,kv_transfer_params={"ppd":tag})
    t=now()
    with urlopen(Request(endpoint(CFG["api"][x["src"]])+"/v1/completions",
                         json.dumps(msg).encode(),{"Content-Type":"application/json"}),timeout=300) as r:
        assert json.load(r)["usage"]["prompt_tokens"]==stop+1
    from .common import NAME
    ack=asyncio.run(handoff(NAME,dict(tag,src=x["src"],until=now()+600_000_000_000)))
    assert ack["size"]==(stop-start)*BYTES
    load(dict(tag,apc=start,ext=stop-start,ids=x["ids"]))
    event("repair",x["id"],begin=t,lo=start,hi=stop)
