"""Single-D, paper Fig 2. Hold new tokens constant, record physical overlap."""
import argparse
import asyncio
import gzip
import hashlib
import json
import random
from statistics import mean

from ride_ppd.common import ROOT, now
from ride_ppd.client import session, start, status, submit
from ride_ppd.evidence import pack, metrics
from run import logs, gather
from probe import ids


async def batch(cli, arm, n, repeat, case, arrival, count):
    root = ROOT/"out"/arm
    root.mkdir(parents=True)
    offsets = logs()
    await start(cli, arm, "probe", 0)
    prefix = ids(2048, f"context {n} {repeat}")
    salt = hashlib.sha256(arm.encode()).hexdigest()
    reached = set()
    gate = asyncio.Event()

    def observe(i, length):
        if length >= 6:
            reached.add(i)
            if len(reached) == n:
                gate.set()

    async def one(i, delta, out, track=False):
        rid = f"{arm}-{i}"
        row, _, times, _ = await submit(cli, arm, rid, rid, 1, [], delta, out, 90+repeat,
                                        lane=0, local=True, micro=arm, salt=salt,
                                        observe=(lambda length: observe(i,length)) if track else None)
        assert row["ok"]
        return dict(row, times=times)
    warm = await one("warm",prefix,1)
    tasks = [asyncio.create_task(one(i, prefix+ids(4, f"{repeat} {i}"),64,True)) for i in range(n)]
    if arrival == "overlap":
        await asyncio.wait_for(gate.wait(),60)
    t = now()
    if case != "base":
        for j in range(count):
            extra = ids(3072 if case=="equal_total" else 1024, f"extra {repeat} {j}")
            data = prefix+extra if case=="append" else extra
            tasks.append(asyncio.create_task(one("add"+str(j), data,64)))
    rows = await asyncio.gather(*tasks)
    stats = await status(cli)
    ev = gather(offsets,arm)
    meta = dict(n=n, repeat=repeat, case=case, count=count, arm=arm, launch=t,
                arrival=arrival, status=stats)
    pack(root,[warm]+rows,ev,meta)
    ext=[]
    for e in ev:
        if e["event"] == "step":
            assert e["inst"]=="D0" and e["ext"] == 0
            r = e["rid"].split("-")[-1]
            if r.startswith("add"):
                assert e["apc"] == (2048 if case=="append" else 0)
                ext.append([e["take"],e["dec"]])
            elif r.isdigit():
                assert e["apc"]==2048 and e["take"]==4
        assert e["event"] not in ("stage","send","recv","load")
    assert len([e for e in ev if e["event"]=="finish"])==len(rows)+1
    assert sum(p for p,_ in ext)==((3072 if case=="equal_total" else 1024)*count if case!="base" else 0)
    result = dict(**meta, decode=metrics(rows[:n]),steps=ext,
                  worst_ms=mean(x["gap"] for x in rows[:n])/1e6)
    (root/"summary.json").write_text(json.dumps(result,indent=2))
    (root/"done").write_text("ok\n")
    print(arm, n, repeat, arrival, case, round(result["decode"]["avg_tpot_ms"],3),
          round(result["worst_ms"],2), ext, flush=True)


async def main(a):
    async with session() as cli:
        rng=random.Random(216)
        j=0
        for n in a.batch:
            for repeat in range(a.repeats):
                order=a.cases.copy()
                rng.shuffle(order)
                for case in order:
                    await batch(cli, f"{a.prefix}{j:03d}", n, repeat, case, a.arrival, a.count)
                    await asyncio.sleep(.3)
                    j+=1


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("prefix")
    ap.add_argument("--batch",nargs="+",type=int,default=[20,100,200])
    ap.add_argument("--repeats",type=int,default=5)
    ap.add_argument("--cases",nargs="+",default=["base","full","append"])
    ap.add_argument("--arrival",choices=["overlap","joint"],default="overlap")
    ap.add_argument("--count",type=int,default=1)
    asyncio.run(main(ap.parse_args()))
