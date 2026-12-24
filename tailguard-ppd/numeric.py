"""Isolated diagnostic: compare the actual greedy choice before teacher forcing.

Uses the existing 'check' instrumentation on both TP ranks. No text or token IDs
are exported. A salted reference must demonstrably compute all prompt positions.
Do not include these synchronous readbacks in throughput measurements.
"""
from collections import defaultdict
from pathlib import Path
import os
import json
import time
import asyncio
import argparse
from driver import ROOT, cases, make_client, request, digest, record,runtime
from placement import landing,repair_at


def choices(start,rows):
    seen=defaultdict(lambda:defaultdict(list))
    for path in ROOT.glob('events-*.jsonl'):
        with path.open('rb') as f:
            f.seek(start.get(path,0))
            for line in f:
                if b'"before_force"' not in line or not line.endswith(b'\n'):continue
                e=json.loads(line)
                if e['request'] in rows:
                    seen[e['request']][path].append(e['token'])
    ret={}
    for rid,r in rows.items():
        vectors=list(seen[rid].values())
        assert len(vectors)==2 and vectors[0]==vectors[1],(rid,list(map(len,vectors)))
        assert len(vectors[0])==r['target_tokens']
        ret[rid]=vectors[0]
    return ret


async def run(a):
    assert a.name.startswith('check')
    cfg=dict(mode='correctness',design='numeric',align_file=(ROOT/'align_local').exists(),
             lanes=a.lanes,salt=a.salt,turns=a.turns,defer=a.defer,boundary=a.boundary,repair=a.repair,
             store=(ROOT/'d_store_policy').read_text().strip() if (ROOT/'d_store_policy').is_file() else 'native',
             audit=(ROOT/'audit_pages').is_file())
    cfg.update(continuation=a.continuation)
    cfg.update(runtime(),cache_v2=a.cache_v2,pattern=a.pattern,original=a.cache_v2,split_control=a.split_control,cold_apc=a.cold_apc,borrow=a.borrow,isolated=a.isolate_keys,checkpoint=a.checkpoint)
    if a.checkpoint!='none':assert a.isolate_keys and not a.boundary and not a.repair
    base=ROOT/'out'/a.name
    base.mkdir(parents=True,exist_ok=False)
    (base/'config.json').write_text(json.dumps(cfg,indent=2)+'\n')
    os.environ['PILOT_LOG']=str(base/'client.jsonl')
    plan=cases(None if a.cache_v2 else a.salt)
    if a.continuation:
        from profile_pair import sample,features
        assert a.turns==3 and a.cache_v2
        for j in a.lanes:
            seq=plan[j][2]
            seq.clear()
            history=[]
            for k in range(a.turns):
                x=history+sample(1024,112000+5*j+2*k)
                y=sample(32,112000+5*j+2*k+1)
                f=features(x,history,y)
                f.update(lane=j,turn=k)
                seq.append(((k,x,y,0.),f))
                history=x+y
    start={p:p.stat().st_size for p in ROOT.glob('events-*.jsonl')}
    rows={}
    pairs=[]
    async with make_client() as client:
        start_all=time.time_ns()
        record(dict(start_all=start_all,window=start_all))
        for j in a.lanes:
            name,side,seq=plan[j]
            from session_cache import History
            cache=History() if a.cache_v2 else None
            todo=[]
            async def full(k,turn,info,tested):
                ref=await request(client,a.name+'-ref-'+name,side,turn,k+1,info,
                    dict(local=True,why='full_reference',original_k=k),
                    cache_salt=f'{a.name}:{j}:{k}:independent-full-computation')
                rows[ref['id']]=ref
                pairs.append((tested['id'],ref['id']))
                print(j,k,len(turn[1]),len(turn[2]),flush=True)
            for k,(turn,info) in enumerate(seq[:a.turns]):
                route=dict(local=k>0,why='test' if k else 'first')
                if a.cache_v2:
                    assert a.isolate_keys and not a.boundary and not a.repair and a.pattern.startswith('P')
                    route['local']=a.pattern[k]=='D'
                    if a.split_control:
                        # Cold APC and an empty directory on each call: no reads.
                        cache=History()
                        route.update(local=True,why='test' if k else 'first_on_D')
                if not k and a.boundary and (cut:=landing(info['input'])):
                    route.update(cut=cut,why='first_cut')
                if a.repair and k==1:
                    cut=repair_at(info['input'],info['context'])
                    assert cut and not a.boundary
                    route.update(local=False,cut=cut,why='borrow' if a.borrow else 'repair')
                tested=await request(client,a.name+'-'+name,side,turn,k,info,route,
                                     cache_salt=(a.name+':test'+(str(k) if a.split_control else '') if a.isolate_keys else None),
                                     cold_apc=a.cold_apc,
                                     checkpoint=a.checkpoint,cache=cache,prior=seq[k-1][1]['input']-1 if k else 0)
                rows[tested['id']]=tested
                # Mark the independent reference as a local follow-up for the
                # shared inference client. original_k records its true position.
                if a.defer:todo.append((k,turn,info,tested))
                else:await full(k,turn,info,tested)
            for entry in todo:await full(*entry)
    obs=choices(start,rows)
    summary=[]
    for left,right in pairs:
        b,c=obs[left],obs[right]
        summary.append(dict(test=left,ref=right,n=len(b),pre_force_sha=digest(b),
                            zeros=b.count(0),reference_zeros=c.count(0),
                            reference_sha=digest(c),
                            disagree=[i for i,(x,y) in enumerate(zip(b,c)) if x!=y]))
    (base/'extra.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(a.name,'disagreements',sum(len(x['disagree']) for x in summary),'of',sum(x['n'] for x in summary))
    (base/'done').touch()


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('name')
    p.add_argument('salt',type=int)
    p.add_argument('--lanes',nargs='+',type=int,default=[0,8,11])
    p.add_argument('--turns',type=int,default=3)
    p.add_argument('--defer',action='store_true',help='run full references after the session')
    p.add_argument('--boundary',action='store_true')
    p.add_argument('--repair',action='store_true')
    p.add_argument('--borrow',action='store_true',help='Use with --repair to reuse cached state at B')
    p.add_argument('--isolate-keys',action='store_true')
    p.add_argument('--cache-v2',action='store_true')
    p.add_argument('--continuation',action='store_true',help='Diagnostic with an unedited generated history')
    p.add_argument('--split-control',action='store_true')
    p.add_argument('--cold-apc',action='store_true',help='Isolate native APC, retain local session store')
    p.add_argument('--pattern',default='PDDPPDDD')
    p.add_argument('--checkpoint',choices=['first','none'],default='none')
    asyncio.run(run(p.parse_args()))
