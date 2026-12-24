"""Paired, seeded two-turn calibration for the upstream PPD grid.
Run on the D host with the same remote and local paths as the SWE workload.
"""
import argparse
import asyncio
import json
import os
from pathlib import Path
import random
from statistics import mean
import time

from driver import ROOT, features, make_client, request, runtime
try:
    from upstream.ppd_decision_engine import T2_WORKLOAD_CONFIGS, QPS_POINTS
except ModuleNotFoundError:
    from ppd_decision_engine import T2_WORKLOAD_CONFIGS, QPS_POINTS


def arrivals(qps, seed, duration=10):
    rand=random.Random(seed)
    s=0.
    result=[]
    for _ in range(int(qps*duration)):
        s+=rand.expovariate(qps)
        if s<duration:
            result.append(s)
    return result


def sample(n,seed):
    # Fixed lengths on both routes. Sessions have distinct first tokens.
    rng=random.Random(seed)
    return [rng.randint(800, 70000) for _ in range(n)]


def metrics(records):
    ttft=[(r['tokens'][0]-r['start'])/1e6 for r in records]
    tpot=[(r['end']-r['tokens'][0])/1e6/(len(r['tokens'])-1) for r in records]
    return dict(avg_ttft_ms=mean(ttft),avg_tpot_ms=mean(tpot),count=len(records))


async def endpoint(client, name, workload, q, seed, local, salt, shape, context, dest, rate, original, cache_v2):
    d=ROOT/'out'/name
    d.mkdir(parents=True,exist_ok=False)
    os.environ['PILOT_LOG']=str(d/'client.jsonl')
    plan=[]
    times=arrivals(q,seed)
    assert times
    for j,t in enumerate(times):
        history=[]
        seq=[]
        for k,(ni,no) in enumerate((context,shape)):
            x=history+sample(ni,seed*1000+j*5+2*k)
            y=sample(no,seed*1000+j*5+2*k+1)
            if not original:x[1]=salt
            f=features(x,history,y)
            f.update(lane=j,arrival=t)
            seq.append(((k,x,y,0.),f))
            history=x+y
        plan.append(seq)
    cfg='2P_2pD' if local else '2P_2D'
    settings=dict(config=cfg,workload=workload,qps=q,seed=seed,salt=salt,
                  t1=context,t2=shape,arrival=times,mode='profile',dest=dest,
                  rate=rate,original=original,cache_v2=cache_v2,align_file=(ROOT/'align_local').exists(),**runtime())
    (d/'config.json').write_text(json.dumps(settings,indent=2)+'\n')
    async def pair(j):
        await asyncio.sleep(max(0.,times[j]-(time.monotonic()-start)))
        from session_cache import History
        cache=History() if cache_v2 else None
        rows=[]
        for k,(turn,f) in enumerate(plan[j]):
            r=await request(client,name+'-cal-'+str(j),'D'+str(j%2),turn,k,f,
                            dict(local=bool(k and local),why='profile' if k else 'first'),
                            cache=cache,cache_salt=f'cal:{name}:{salt}' if original else None)
            rows.append(r)
        return rows
    start=time.monotonic()
    wall=time.time_ns()
    with (d/'client.jsonl').open('a') as f:
        print(json.dumps(dict(window=wall,start_all=wall)),file=f)
    pairs=await asyncio.gather(*(pair(j) for j in range(len(times))))
    end=max(r[1]['end'] for r in pairs)
    obj=dict(**settings,success_rate=1.0,turn1=metrics([r[0] for r in pairs]),
             turn2=metrics([r[1] for r in pairs]),seconds=(end-wall)/1e9)
    (d/'result.json').write_text(json.dumps(obj,indent=2)+'\n')
    (d/'done').touch()
    print(name,cfg,len(pairs),round(obj["seconds"],2),obj['turn2'],flush=True)
    return obj


async def run(a):
    p=ROOT/a.dest
    async with make_client(total=600) as client:
        for idx,ss in enumerate(a.points.split(',')):
            work,qs=ss.split('@')
            q=next(x for x in QPS_POINTS if x==float(qs))
            shape=T2_WORKLOAD_CONFIGS[work]
            context=[1024,1024] if a.ctx=='large' else [128,128]
            label=a.ctx+'_'+work
            seed=a.seed+idx
            endpoints=[False,True] if (idx+a.reverse)%2==0 else [True,False]
            results={}
            for local in endpoints:
                name=a.batch+str(idx)+('D' if local else 'P')
                results[local]=await endpoint(client,name,label,q,seed,local,
                    a.salt+idx*2+int(local),[shape['input'],shape['output']],context,a.dest,a.rate,a.original,a.cache_v2)
                await asyncio.sleep(1)
            for obj in results.values():
                target=p/obj["config"]/f'{obj["config"]}_{label}_{q}.json'
                target.parent.mkdir(parents=True,exist_ok=True)
                with target.open('x') as f:
                    json.dump(obj,f,indent=2)
                    f.write('\n')
            pd,ap=[results[v]['turn2'] for v in (False,True)]
            score=2-ap['avg_ttft_ms']/pd['avg_ttft_ms']-ap['avg_tpot_ms']/pd['avg_tpot_ms']
            print(label,q,'S',round(score,5),flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('batch')
    ap.add_argument('points')
    ap.add_argument('salt',type=int)
    ap.add_argument('--seed',type=int,default=112)
    ap.add_argument('--cache-v2',action='store_true')
    ap.add_argument('--reverse',action='store_true')
    ap.add_argument('--original',action='store_true')
    ap.add_argument('--rate',type=int,choices=(0,1,5,10),default=1)
    ap.add_argument('--dest',default='profiles')
    ap.add_argument('--ctx',choices=('large','small'),default='large')
    asyncio.run(run(ap.parse_args()))
