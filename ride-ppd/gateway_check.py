"""Paired control experiment for the Local gateway on a single D.

Only the timed completion POST changes. Both paths keep the same vLLM input
metadata, cache salts, stream parser, background requests and worker probes.
The RIDE lifecycle calls remain outside the timed region in both paths.
"""
import asyncio
import json
from gateway_schedule import plan

from interference import batch
from ride_ppd.client import session, sig, URL
from ride_ppd.common import CFG, ROOT, endpoint


class Direct:
    def __init__(self, cli):
        self.cli=cli

    def get(self, *args, **kwargs):
        return self.cli.get(*args, **kwargs)

    def post(self, url, *, json):
        if url == URL+"/begin":
            return self.cli.post(url,json=json)
        assert url==URL+"/v1/completions"
        obj=json.copy()
        x=obj.pop("ppd")
        assert x["local"] and x["lane"]==0 and not x["audit"] and x["micro"]
        obj["kv_transfer_params"]={"ppd":dict(id=x["id"],n=x["n"],proof=sig(obj["prompt"]),
                                              wire=False,micro=x["micro"],audit=False)}
        return self.cli.post(endpoint(CFG["api"]["D0"])+"/v1/completions",json=obj)


async def run():
    async with session() as cli:
        for j,p in enumerate(plan()):
            arm=f"gw{j:03d}"
            folder=ROOT/"out"/arm
            if (folder/"done").exists():
                continue
            if (ROOT/"pause").exists():
                break
            c=Direct(cli) if p["direct"] else cli
            await batch(c,arm,p["n"],p["repeat"],p["kind"],"overlap",1)
            status=json.loads((folder/"case.json").read_bytes())["status"]
            z=0 if p["direct"] else 1+p["n"]+(p["kind"]!="base")
            assert status["requests"]==z and status["inflight"]==0 and status["errors"]==0
            await asyncio.sleep(.3)


if __name__=="__main__":
    asyncio.run(run())
