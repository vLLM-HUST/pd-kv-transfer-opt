"""Short concurrent numerical regression. Never include these times in performance."""
from driver import ROOT,Reservation,cases,request,make_client,record,digest,runtime
from numeric import choices
from session_cache import History
import asyncio
import json
import os
import sys
import time


async def run(name):
    assert name.startswith('check') and not (ROOT/'audit_pages').exists()
    path=ROOT/'out'/name
    path.mkdir()
    os.environ['PILOT_LOG']=str(path/'client.jsonl')
    plan=cases(None)
    # First three turns from all 30 clients. Include exactly the real handoff
    # then two local prefills. A separate reference always reads an empty key.
    cfg=dict(mode='correctness',design='numeric',cache_v2=True,original=True,
             audit=False,parallel_clients=30,reserve=169,pattern='PDD',turns=3,
             **runtime())
    (path/'config.json').write_text(json.dumps(cfg,indent=2)+'\n')
    start={p:p.stat().st_size for p in ROOT.glob('events-*.jsonl')}
    t0=time.time_ns()
    record(dict(start_all=t0,window=t0))
    rows={}
    pairs=[]
    guards={side:Reservation(169) for side in ('D0','D1')}
    async with make_client(total=660) as client:
        async def test(j):
            s,side,seq=plan[j]
            h=History()
            await asyncio.sleep(.7*(j//2))
            for k,(turn,info) in enumerate(seq[:3]):
                if k:await asyncio.sleep(turn[3])
                r=await request(client,name+'-'+s,side,turn,k,info,
                    dict(local=bool(k),why='test' if k else 'first'),
                    guards[side],cache_salt=name,cache=h)
                rows[r['id']]=r
        await asyncio.gather(*(test(j) for j in range(len(plan))))
        print('concurrent completed',len(rows),flush=True)
        async def reference(slot):
            # One at a time per D to keep the independent reference isolated.
            for j in range(slot,len(plan),2):
                s,side,seq=plan[j]
                for k,(turn,info) in enumerate(seq[:3]):
                    r=await request(client,name+'-ref-'+s,side,turn,k+1,info,
                        dict(local=True,why='full_reference',original_k=k),
                        cache_salt=f'{name}-isolated-{j}-{k}')
                    rows[r['id']]=r
                    pairs.append((name+'-'+s+'-'+str(turn[0]),r['id']))
                print('reference finished',j,flush=True)
        await asyncio.gather(reference(0),reference(1))
    pre=choices(start,rows)
    summary=[]
    for i,j in sorted(pairs):
        x,y=pre[i],pre[j]
        summary.append(dict(test=i,ref=j,n=len(x),pre_force_sha=digest(x),
            reference_sha=digest(y),zeros=x.count(0),reference_zeros=y.count(0),
            disagree=[k for k,(u,v) in enumerate(zip(x,y,strict=True)) if u!=v]))
    assert len(summary)==90
    (path/'extra.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(name,sum(len(r['disagree'])for r in summary),sum(r['n'] for r in summary),flush=True)
    (path/'done').touch()


if __name__=='__main__':asyncio.run(run(sys.argv[1]))
