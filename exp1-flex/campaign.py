"""Run one arm at a time. Every next arm is gated by the worker traces."""
import asyncio
from array import array
import json
from pathlib import Path
import sys
from statistics import mean
import time

from capture import begin,save
from ride_ppd.client import session,submit
from ride_ppd.common import ROOT, now
from work import generate
from verify import verify


async def run(cli,arm):
    workload,mode=arm[:2],arm[2]
    plan,proof=generate(ROOT,workload)
    # Diagnostic F exercises the deployed controller's explicit sticky routes.
    # No editing controller/engine code or switching audit mode between arms.
    fixed=mode=='F'
    if fixed:assert workload=='W2'
    case=await begin(cli,arm,'probe' if fixed else mode)
    if fixed:case[2]['diagnostic']='fixed-local'
    origin=case[2]["origin"]
    rows=[]
    ts={}
    async def play(i,item):
        at,sid,turns=item
        release=origin+at
        await asyncio.sleep(max(0.,(release-now())/1e9))
        history=[]
        flags={}
        if fixed:
            lane=proof[i]['lane']+(2 if proof[i]['long'] else 0)
            flags=dict(lane=lane,local=True,audit=False)
        for k,(delta,y) in enumerate(turns,1):
            rid=f"{arm}-{i}-{k}"
            row,tokens,times,_=await submit(cli,arm,rid,sid,k,history,delta,y,42+i*1009+k,
                                           timeout=1800,planned=release if k==1 else None,**flags)
            assert row["ok"] and row["out"]==y
            rows.append(dict(row,session=i))
            ts[rid]=array("Q",times)
            history.extend(delta)
            history.extend(tokens)
            if len(rows)%50==0:
                print(arm,len(rows),round((now()-origin)/1e9,2),flush=True)
    errors = await asyncio.gather(*(play(i,item) for i,item in enumerate(plan)),return_exceptions=True)
    for err in errors:
        if isinstance(err,BaseException):raise err
    ev=await save(cli,case,rows,ts,work=workload,seed=42,offered=1,plan=proof)
    d=case[0]
    summary=verify(rows,ev,case[2],ts)
    print('COMPLETE',arm,summary,flush=True)
    (d/'summary.json').write_text(json.dumps(summary,indent=2)+"\n")
    (d/'done').write_text('ok\n')


async def main(arms):
    async with session() as cli:
        for a in arms:
            if (ROOT/'pause').exists():
                print("Pause requested",a)
                break
            assert a[:2] in ("W1","W2") and a[2] in "ABCDEF" and a[3:].isdigit()
            print("START",a,time.strftime("%H:%M:%S",time.gmtime()),flush=True)
            await run(cli,a)


if __name__=="__main__":
    asyncio.run(main(sys.argv[1:]))
