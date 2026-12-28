"""Check stochastic response variation independently from cache restoration.

Use the first 16 prompts and generation seeds of grid004. Fresh namespaces
throughout. Record hashes and equal-prefix counts, never output tokens.
"""
import asyncio
import json
import sys

from ride_ppd.client import session, start, submit, status
from ride_ppd.common import ROOT, now
from ride_ppd.evidence import pack
from ride_ppd.workload import synthetic
from run import logs, gather


def lcp(x,y):
    assert len(x)==len(y)
    return next((j for j,(a,b) in enumerate(zip(x,y)) if a!=b), len(x))


async def run(arm):
    directory=ROOT/"out"/arm
    directory.mkdir(parents=True)
    seed=533868983
    xs=synthetic("small_tiny",6,seed)[:16]
    off=logs()
    rows,answers=[],{}
    async with session() as client:
        await start(client,arm,"probe",0)
        for k in ("solo","repeat","batch","batch2","other_seed","wire","wire2",
                  "greedy","greedy_batch","greedy_wire"):
            solo=k in ("solo","repeat","greedy")
            local="wire" not in k
            temp=0. if k.startswith("greedy") else .8
            async def one(i):
                rid=f"{arm}-{k}-{i}"
                delta,y=xs[i][2][0]
                sampling_seed=seed+1009*i+1+(k=="other_seed")
                r,out,_,_=await submit(client,arm,rid,rid,1,[],delta,y,sampling_seed,lane=i%2,
                                       temp=temp,local=local,audit=not local)
                assert r["ok"]
                rows.append(dict(**r,group=k,index=i,temperature=temp,local=local,solo=solo))
                answers[k,i]=out
            step=2 if solo else len(xs)
            for j in range(0,len(xs),step):
                await asyncio.gather(*(one(i) for i in range(j,j+step)))
            print(k,len(rows),flush=True)
        state=await status(client)
    pairs=[]
    for a,b in (("solo","repeat"),("solo","batch"),("batch","batch2"),("batch","other_seed"),
                ("solo","wire"),("wire","wire2"),("greedy","greedy_batch"),("greedy","greedy_wire")):
        prefix=[lcp(answers[a,i],answers[b,i]) for i in range(len(xs))]
        pairs.append(dict(a=a,b=b,prefix=prefix))
        print(a,b,prefix,flush=True)
    pack(directory,rows,gather(off,arm),dict(arm=arm,status=state,pairs=pairs,via="grid004"))
    (directory/"done").write_text("ok\n")


if __name__=="__main__":
    asyncio.run(run(sys.argv[1]))
