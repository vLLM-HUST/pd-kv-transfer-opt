"""Evidence checks independent of inference APIs. No private data needed."""
from array import array
from collections import Counter,defaultdict
import gzip
import json
import math
from pathlib import Path
from statistics import mean
import random

BYTES=48*8*128*2*2
instances=("P0","P1","D0","D1")


def read(d):
    d=Path(d)
    def lines(n):
        with gzip.open(d/(n+'.jsonl.gz')) as f:return [json.loads(line) for line in f]
    rows=lines("requests")
    return rows,lines("events"),json.loads((d/'case.json').read_bytes())


def stamps(d,rows):
    raw=memoryview(gzip.decompress((Path(d)/"times.u64.gz").read_bytes())).cast('Q')
    i=0
    out={}
    for x in rows:
        out[x['id']]=raw[i:i+x['out']]
        i+=x['out']
    assert i==len(raw)
    return out


def span(iv):
    last=total=0
    for a,b in sorted(iv):
        assert b>=a
        total+=max(0,b-max(a,last))
        last=max(last,b)
    return total


def index(ev):
    out=defaultdict(lambda:defaultdict(list))
    for e in ev:out[e['rid']][e['event']].append(e)
    return out


def effective_mode(meta):
    if meta.get('diagnostic')=='fixed-local':
        assert meta['arm'].startswith('W2F') and meta['mode']==meta['status']['mode']=='probe'
        return 'F'
    return meta['mode']


def verify(rows,ev,meta,times=None):
    arm=meta['arm']
    mode=effective_mode(meta)
    formal=mode!='probe'
    assert rows and {r['id'] for r in rows}=={e['rid'] for e in ev if e['event']=='route'}
    assert len(rows)==len({r['id'] for r in rows})==meta['status']['requests']
    assert not meta['status']['inflight'] and not meta['status']['errors']
    assert not any(e['event'] in ('wire_error','error','expired','expired_rpc') for e in ev)
    idx=index(ev)
    counted=Counter()
    pf=Counter()
    batch_time=0
    for e in ev:
        if e['event']!='batch':continue
        assert 0<e['ms']<60000 and e['schedule']<=e['enter']<=e['begin']<=e['returned']<=e['ns'],e
        assert e['inst'] in instances and (e['dec'] or e['pf'])
        for rid in e['dec']:counted[rid,e['inst']]+=1
        for rid in e['pf']:pf[rid,e['inst']]+=1
        batch_time+=e['ms']
    if formal:
        assert len(rows)==452 and sum(r['out'] for r in rows)==124713 and len(meta['plan'])==100
        c=Counter()
        al=[]
        rng=random.Random(42)
        t=0.
        for i,r in enumerate(meta['plan']):
            t+=rng.expovariate(1.)
            assert r['session']==i and r['arrival']==round(t*1e9)
            assert r['long']==(r['turns'][0]['add']>=512)
            al.append((c[r['long']]+2*r['long'])%4)
            c[r['long']]+=1
    rr={}
    size=0
    losses=Counter()
    copies=0
    for row in sorted(rows,key=lambda v:v['begin']):
        rid=row['id']
        assert row['ok'] and row['out']==row['target'] and row['n']==row['hist']+row['add']
        assert row['begin']<=row['first']<=row['last']<=row['end']
        if times is not None:
            s=times[rid]
            assert len(s)==row['out'] and s[0]==row['first'] and s[-1]==row['last']
            assert all(x<=y for x,y in zip(s,s[1:]))
        es=idx[rid]
        act,=es['route']
        k=row['turn']
        assert act['turn']==k and act['ctx']==row['hist'] and act['added']==row['add'] and act['target']==row['target']
        dest=act['dest']
        prod="P"+str(act['lane'])
        wire=not act['local']
        if formal:
            i=row['session']
            plan=meta['plan'][i]
            t=plan['turns'][k-1]
            assert (row['added'],row['seed'],row['target'],row['add'])==(t['added'],t['seed'],t['y'],t['add'])
            if k==1:
                assert row['hist']==0 and row['planned']==meta['origin']+plan['arrival']
            else:
                prev=rr[i]
                assert row['prefix']==prev['joined'] and prev['turn']==k-1 and row['begin']>=prev['end']
            rr[i]=row
            assert act["long"]==plan['long']
            expect=mode=='A' or (k==1 and (mode=='B' or (mode in ('C','D') and not plan['long'])))
            required=instances[al[i]] if mode=='E' else ('P' if mode in ('D','F') and plan['long'] else 'D')+str(plan['lane'])
            assert wire==expect and dest==required and act['lane']==int(dest[-1]),(rid,act,required)
        need={dest,prod} if wire else {dest}
        assert len(es['finish'])==len(need) and {x['inst'] for x in es['finish']}==need,(rid,es['finish'])
        assert {e['inst'] for e in es['step']}==need
        for f in es['finish']:
            inst=f['inst']
            y=1 if wire and inst==prod else row['out']
            assert f['outputs']==y and not f['preemptions'],f
            assert counted.pop((rid,inst),0)==y-1,(rid,inst,y,'decode conservation')
            steps=[e for e in es['step'] if e['inst']==inst]
            assert pf.pop((rid,inst),0)==len(steps),(rid,inst,'prefill batches')
            s=steps[0]
            pos=s['apc']+s['ext']
            valid=max(0,row['hist']-1)//128*128
            assert 0<=s['apc']<=valid and s['apc']%128==0,(rid,s,valid)
            if k==1:assert s['apc']==0
            if valid>s['apc']:losses[inst]+=valid-s['apc']
            for j,e in enumerate(steps):
                assert e['start']==pos and e['apc']==s['apc'] and e['ext']==s['ext'] and e['n']==row['n']
                assert e['take']>0 and e['last']==(j==len(steps)-1)
                pos+=e['take']
            assert pos==row['n']
            if wire and inst==dest:
                assert s['ext']==row['n']-1-s['apc'] and len(steps)==1 and s['take']==1
                copies+=s['ext']
            else:assert s['ext']==0
        assert len(es['pdone'])==int(wire)
        for name in ['stage','send','recv','load']:assert len(es[name])==int(wire),(rid,name)
        if wire:
            assert dest.startswith("D")
            lo=max(0,row['hist']-1)//128*128
            a,b,c1,d=[es[z][0] for z in ('stage','send','recv','load')]
            assert a['inst']==b['inst']==prod and c1['inst']==d['inst']==dest
            assert a['wire_start']==lo and a['wire_end']==row['n']-1
            assert b['rate']==10**9 and b['due']<=b['ns']
            assert d['start']==lo and d['end']==row['n']-1
            assert a['size']==b['size']==c1['size']==d['copied']*BYTES==(row['n']-1-lo)*BYTES
            assert c1['queued']<=c1['begin']<=c1['end']<=d['begin']
            size+=b['size']
            if not formal:assert b['sha']==c1['sha']==d['checked'] and b['sha']
            if es['repair']:
                repair,=es['repair']
                key=rid+'-fill'
                fill=idx[key]
                assert pf.pop((key,prod),0)==len(fill['step'])>0 and not counted[key,prod]
                assert fill['finish'][0]['outputs']==1
                assert repair['hi']==lo and repair['lo']==next(e['apc'] for e in es['step'] if e['inst']==dest)
                length=(lo-repair['lo'])*BYTES
                assert all(fill[n][0]['size']==length for n in ('stage','send','recv'))
                assert fill['load'][0]['copied']*BYTES==length
                if not formal:assert fill['send'][0]['sha']==fill['load'][0]['checked']!=None
                size+=length
    assert not pf and not +counted,(pf.most_common(2),counted.most_common(2))
    assert size==copies*BYTES==sum(e['size'] for e in ev if e['event']=='send')
    active=span((e['begin'],e['ns'])for e in ev if e['event']=='send')
    seconds=(max(r['end']for r in rows)-meta['origin'])/1e9
    if formal:
        assert len(rr)==100 and all(x['turn']==len(meta['plan'][i]['turns']) for i,x in rr.items())
        assert sum(r['add']for r in rows if r['turn']==1)==(12390 if arm[1]=='1' else 89190)
        assert max(r['begin']-r['planned'] for r in rows if r['turn']==1)<150_000_000
    return dict(seconds=seconds,tokens=sum(r['out']for r in rows),throughput=sum(r['out']for r in rows)/seconds,
                kv=size,gbps=size*8/active if active else 0,losses=dict(losses),device_ms=batch_time,
                ttft=mean((r['first']-r['begin'])/1e9 for r in rows))
