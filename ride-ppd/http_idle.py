"""Check the front-end connection lifetime against a vLLM HTTP listener.

Only POST /health (method not allowed) is used. No inference is submitted.
Separate pools and a small sweep around the server's 5 second idle timeout
test the client-side retirement policy, not model latency.
"""
import asyncio
import json
from pathlib import Path
import aiohttp
from ride_ppd.common import CFG,ROOT,endpoint


async def one(delay,keep,repeat):
    reuse=[]
    trace=aiohttp.TraceConfig()
    async def log(*_):
        reuse.append(True)
    trace.on_connection_reuseconn.append(log)
    opts={} if keep is None else dict(keepalive_timeout=keep)
    url=endpoint(CFG["api"]["D1"])+"/health"
    timer=asyncio.get_running_loop()
    async with aiohttp.ClientSession(connector=aiohttp.TCPConnector(**opts),trace_configs=[trace]) as cli:
        async with cli.post(url) as response:
            status=response.status
            await response.read()
        assert status in (200,405)
        t=timer.time()
        await asyncio.sleep(delay)
        actual=timer.time()-t
        try:
            async with cli.post(url) as response:
                assert response.status==status
                await response.read()
            outcome="ok"
        except aiohttp.ClientError as e:
            outcome=type(e).__name__
        return dict(repeat=repeat,wait=delay,idle_s=actual,keepalive=keep,reused=bool(reuse),
                    status=status,outcome=outcome)


async def main():
    rows=[]
    dest=ROOT/"http-idle.json"
    assert not dest.exists()
    for k in range(3):
        group=await asyncio.gather(*(one(wait,keep,k) for wait in
            (.2,3.,4.980,4.992,4.994,4.996,4.997,4.998,4.999,5.,5.001,5.010)
            for keep in (None,2.)))
        rows.extend(group)
    dest.write_text(json.dumps(rows,indent=2)+"\n")
    for keep in (None,2.):
        group=[r for r in rows if r["keepalive"]==keep]
        print(keep,len(group),sum(r["reused"] for r in group),
              [r["outcome"] for r in group if r["outcome"]!="ok"])
        if keep:
            assert all(r["outcome"]=="ok" and r["reused"]==(r["idle_s"]<keep) for r in group)


if __name__=="__main__":
    asyncio.run(main())
