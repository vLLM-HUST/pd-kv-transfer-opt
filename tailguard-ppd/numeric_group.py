"""Compare pre-sampling choices against independent full forwards.

Run only on a reserved server. Each batch is submitted simultaneously on D
without a prior P handoff. References have a private cache namespace.
"""
from pathlib import Path
import argparse
import os
import json
import time
import asyncio
from driver import ROOT, cases, make_client, digest, request, record, local_phase
from numeric import choices


async def compare(a):
    assert a.name.startswith('check')
    d=ROOT/'out'/a.name
    d.mkdir(parents=True,exist_ok=False)
    os.environ['PILOT_LOG']=str(d/'client.jsonl')
    plan=cases(a.salt)
    cfg=dict(mode='correctness',design='numeric',phase=a.phase,lanes=a.lanes,turns=a.turns,
        salt=a.salt,grouped=True,isolate_keys=a.isolate_keys,audit=(ROOT/'audit_pages').is_file())
    (d/'config.json').write_text(json.dumps(cfg,indent=2)+'\n')
    start={p:p.stat().st_size for p in ROOT.glob('events-*.jsonl')}
    rows={}
    pairs=[]
    async with make_client() as client:
        t0=time.time_ns()
        record(dict(start_all=t0,window=t0))
        async def submit(j,k,is_ref):
            name,side,seq=plan[j]
            turn,f=seq[k]
            n=a.name+'-'+('ref-' if is_ref else '')+name
            cache_salt=f'{n}:{k}:no_cache' if is_ref else (a.name if a.isolate_keys else None)
            why='full_reference' if is_ref else ('first_on_D' if not k else 'test')
            r=await request(client,n,side,turn,k+int(is_ref),f,
                            dict(local=True,why=why,original_k=k),cache_salt=cache_salt)
            rows[r['id']]=r
            return r['id']
        test={}
        with local_phase(a.phase):
            for k in range(a.turns):
                ids=await asyncio.gather(*(submit(j,k,False) for j in a.lanes))
                for j,i in zip(a.lanes,ids):test[j,k]=i
                print('served',k,len(ids))
        for (j,k),i in test.items():
            pairs.append((i,await submit(j,k,True)))
            print('verified forward',j,k)
    pre=choices(start,rows)
    summary=[]
    for i,j in pairs:
        x,y=pre[i],pre[j]
        summary.append(dict(test=i,ref=j,n=len(x),pre_force_sha=digest(x),reference_sha=digest(y),
            zeros=x.count(0),reference_zeros=y.count(0),
            disagree=[k for k,(a0,b) in enumerate(zip(x,y)) if a0!=b]))
    (d/'extra.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(a.name,'differences',sum(len(v['disagree']) for v in summary),'of',sum(v['n'] for v in summary))
    (d/'done').touch()


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('name')
    p.add_argument('salt',type=int)
    p.add_argument('--lanes',type=int,nargs='+',default=[0,1,2,3,8,11])
    p.add_argument('--phase',choices=['native','gate','separate','pipeline','priority','small'],default='separate')
    p.add_argument('--turns',type=int,default=2)
    p.add_argument('--isolate-keys',action='store_true',help='Same input salt as the paired run with a new cache namespace')
    asyncio.run(compare(p.parse_args()))
