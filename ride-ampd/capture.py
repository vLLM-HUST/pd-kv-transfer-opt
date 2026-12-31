"""Arm-scoped trace capture; close with an unmeasured heartbeat on each rank."""
import asyncio
from array import array
import gzip
import json
import os
from pathlib import Path
import time
from urllib.request import urlopen

from ride_ppd.common import CFG, ROOT, endpoint, now
from ride_ppd.client import start, submit, status


def ready():
    for port in CFG['api'].values():
        with urlopen(endpoint(port)+"/health",timeout=5) as r:
            assert r.status==200

def logs():
    return {p:p.stat().st_size for p in (ROOT/"logs").glob("*.jsonl")}

def gather(offsets,arm):
    rows=[]
    for p in logs():
        with p.open("rb") as f:
            f.seek(offsets.get(p,0))
            for line in f:
                e=json.loads(line)
                if e["rid"].startswith(arm+"-") or e["rid"]==arm:
                    rows.append(e)
    return sorted(rows,key=lambda x:x['ns'])

async def begin(cli,arm,mode):
    ready()
    out=ROOT/"out"/arm
    out.mkdir(parents=True)
    offsets=logs()
    origin=await start(cli,arm,mode,pad=.25)
    return out,offsets,dict(arm=arm,mode=mode,origin=origin)

async def drain(cli,arm):
    for i in range(120):
        s=await status(cli)
        if not s['inflight']:break
        await asyncio.sleep(.05)
    assert s['inflight']==0 and s['arm']==arm and not s['errors'],s
    await asyncio.sleep(.15)
    name="drain"+arm
    await start(cli,name,'probe')
    await asyncio.gather(*(submit(cli,name,f"{name}-{j}-1",f"tail{j}",1,[],[23,32,47,54,77,32,65,14],2,31,
                                  local=False,lane=3*j,temp=0) for j in range(2)))
    return s

async def save(cli,run,rows,ts,**extra):
    d,offsets,meta=run
    arm=meta['arm']
    meta.update(extra,status=await drain(cli,arm))
    ev=gather(offsets,arm)
    for f,data in (("requests",rows),("events",ev)):
        with gzip.open(d/(f+".jsonl.gz"),"wt",compresslevel=3) as fp:
            for r in data:
                fp.write(json.dumps(r,separators=(",",":"),allow_nan=False)+"\n")
    with gzip.open(d/"times.u64.gz","wb",compresslevel=1) as fp:
        for r in rows:fp.write(ts[r["id"]].tobytes())
    (d/"case.json").write_text(json.dumps(meta,indent=2,allow_nan=False)+"\n")
    return ev
