"""Reproduce inclusive output throughput, routing, work and user-visible stalls.

Run python -B tailguard-ppd/analyze.py. No model or private prompt is required.
"""
import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
import math
import tempfile
from evidence import ROOT, NS, area, batches, load, quant, read, records, serialize, write
from policy import Route, classify_workload, classify_context_length, find_nearest_qps
from placement import Live
from delayed import Delayed,verify as verify_delayed


def profile_tables(base,finished=None):
    refs={}
    pairs={}
    for d in batches(base):
        for f in d.glob('*/result.json'):
            r=read(f)
            if r.get('mode')!='profile':continue
            key=(r.get('dest','profiles'),r['config'],r['workload'],r['qps'])
            assert key not in refs,key
            refs[key]=r
            if r.get('original'):
                actual={(s['features']['lane'],s['k']):(s['digest'],s['target_sha'])
                        for s in records(f.parent/'client.jsonl.gz') if 'id'in s}
                pkey=(key[0],*key[2:])
                assert actual==pairs.setdefault(pkey,actual)
            if finished is not None:
                finished[key]=max(v['end'] for v in records(f.parent/'client.jsonl.gz') if 'id' in v)
    return refs


def rebuild(folder,refs):
    for (dest,cfg,label,q),v in refs.items():
        serialize(folder/dest/cfg/f'{cfg}_{label}_{q}.json',v)


def mean_or_none(seq):
    a=list(seq)
    return mean(a) if a else None


def verify_cal(arm,x,ref):
    for k in (0,1):
        req=[r for r in x['rqs'].values() if r['k']==k]
        assert len(req)==len(ref['arrival'])
        assert all([r['n'],r['y']]==(ref['t1'] if not k else
            [sum(ref['t1'])+ref['t2'][0],ref['t2'][1]]) for r in req)
        v=ref['turn'+str(k+1)]
        for key in ('ttft_ms','tpot_ms'):
            assert math.isclose(mean(r[key] for r in req),v['avg_'+key])
    assert all(r['rate']==ref.get('rate',1) for r in x['rqs'].values() if not r['local'])


def verify_numeric(x,pairs):
    result=[]
    for e in pairs:
        i,j=e['test'],e['ref']
        r,ref=x['rqs'][i],x['rqs'][j]
        v=x['vs'][i]
        assert e['n']==r['y']==ref['y'] and ref['d']==ref['n']==r['n']
        assert ref['local'] and r['decode']==ref['decode']
        assert all(v[k]==x['vs'][j][k] for k in ('digest','target_sha'))
        assert bool(e['disagree'])==(e['pre_force_sha']!=e['reference_sha'])
        assert all(0<=t<e['n'] for t in e['disagree'])
        result.append(dict(id=i,ref=j,lane=r['lane'],k=r['k'],prompt=r['n'],fa=r['fa'],ssm=r['ssm'],
            selected=r['selected'],d=r['d'],reused=r['d_reused'],tokens=e['n'],
            different=len(e['disagree']),zeros=e.get('zeros'),ref_zeros=e.get('reference_zeros')))
    assert len(result)*2==len(x['vs'])
    return result


def verify_plan(a,x,ref):
    cfg,vs=x['cfg'],x['vs']
    m=cfg['mode']
    if m in ('profile','correctness'):return
    plan={}
    by_lane=defaultdict(list)
    for i,v in vs.items():
        assert v['id'].startswith(a+'-')
        f=v['features']
        if cfg.get('original'):assert f['original']==v['digest']
        assert f['append']+f['context']==v['input_tokens']
        j,k=f['lane'],v['k']
        assert v['decode']=='D'+str(j%2)
        assert (j,k) not in plan
        plan[j,k]=(i[len(a)+1:],v['decode'],v['input_tokens'],v['target_tokens'],
                   f['gap'],f['original'],v['target_sha'],f['append'],f['context'])
        by_lane[j].append(v)
        if not v['local'] and (k>0 or cfg.get('version',0)>=5):
            assert x['rqs'][i]['rate']==cfg.get('rate',1),(a,i)
    for j,seq in by_lane.items():
        seq=sorted(seq,key=lambda v:v['k'])
        assert [v['k'] for v in seq]==list(range(len(seq)))
        for l,r in zip(seq,seq[1:]):
            assert r['start']>=l['end']
            if r['k']>1 or cfg['design']=='cold':
                dt=(r['start']-l['end'])/NS
                assert dt>=r['features']['gap']-.005
        first_local=(m=='all_d' or m in Delayed.methods or (m in ('long_cut','long_pd','long_repair') and seq[0]['input_tokens']-1<4096))
        assert seq[0]['local']==first_local
    if cfg['design'] in ('smoke','probe'):return
    start=cfg.get('start_from','window')
    assert len(by_lane)==30 and len(plan)==(150 if start=='next5' else 230)
    if start=='window':
        assert sum(v['target_tokens'] for v in vs.values() if v['k'])==11680
    elif start=='origin':
        assert sum(v['target_tokens'] for v in vs.values())==12954
        assert all(v['k']==v['features']['turn'] for v in vs.values())
    elif start=='next5':
        assert cfg['original'] and all(len(seq)==5 for seq in by_lane.values())
        assert sum(v['target_tokens'] for v in vs.values())==17804
        assert sum(v['input_tokens']for v in vs.values()if not v['k'])==660708
    else:
        raise ValueError(start)
    if not ref:ref.update(plan)
    assert plan==ref,a


def route_check(x,folder):
    c=x['cfg']
    if c['mode'] in Delayed.methods:
        return verify_delayed(x)
    if c['mode'] in Live.methods:
        rule=Live(c['mode'],c['seed'])
        ev=sorted((t,phase,i) for i,v in x['vs'].items()
                  for phase,t in enumerate((v['start'],v['tokens'][0],v['end'])))
        for t,phase,i in ev:
            v=x['vs'][i]
            f=v['features']
            j,k=f['lane'],v['k']
            if phase==0:
                decision=rule.decide(f,v['decode'],k)
                assert all(v[key]==val for key,val in decision.items()),(i,decision,v['seen'])
            elif phase==1:rule.first(j,k)
            else:rule.finish(j,k)
        assert not any(sum(v.values()) for v in (rule.inflight,rule.to_first,rule.decoding,rule.wire,rule.backlog))
        return
    if c['mode'] not in ('dynamic','literal','paper','aligned'):return
    rule=Route(c['mode'],folder/c['profile'],c['wt'],c['wp'],c['hint'],c['threshold'])
    for j,v in enumerate(sorted(x['vs'].values(),key=lambda v:v['ordinal'])):
        assert j+1==v['ordinal']
        q=j/max(1.,(v['when']-c['origin'])/NS)
        assert math.isclose(q,v['qps'])
        ni,no,nc=v['ni'],v['no'],v['nc']
        f=v['features']
        assert no==(c['hint'] or v['target_tokens'])
        if c['mode'] in ('dynamic','paper'):
            assert (ni,nc)==(f['append'],f['context'])
        if c['mode']=='literal':
            assert (ni,nc)==(f['raw_input'],f['raw_context'])
        assert v['ctx']==classify_context_length(nc) and v['work']==classify_workload(ni,no)
        assert v['qbin']==find_nearest_qps(q)
        use=rule.engine.should_use_ppd(v['k']+1,ni,no,q,nc)
        assert use==v['local']
        t=rule.engine.performance_data.get(('large' if v['ctx']=='huge' else v['ctx'],v['work'],v['qbin']))
        reason=('first' if not v['k'] else 'bypass' if ni<c['threshold'] else
                'missing' if t is None else 'large_for_huge' if v['ctx']=='huge' else 'lookup')
        assert reason==v['why'],(v['id'],reason,v['why'])
        if reason in ('lookup','large_for_huge'):
            assert t==v['table'] and (t['score']>0)==use
        if reason=='missing':
            assert use and 'table' not in v
            # This uncovered cell is retained strictly as a fallback diagnostic.
            assert v['id']=='paper1-swe-29-2',v['id']


def match_prior(base,plan):
    old=base.parent/'2026-12-23-tailguard-30-2p2d'/'raw'/'B.csv'
    if not plan or not old.exists():return
    with old.open(newline='') as f:
        prior=list(csv.DictReader(f))
    assert len(prior)==len(plan)
    for r in prior:
        assert plan[int(r['lane']),int(r['turn'])][:7]==(
            r['id'][2:],r['decode'],int(r['input']),int(r['output']),float(r['gap']),
            r['original'],r['target'])


def concurrency(rows):
    events=sorted((t,n) for r in rows for t,n in ((r['start'],1),(r['end'],-1)))
    k=high=0
    for t,n in events:
        k+=n
        high=max(k,high)
    return high


def summary(a,x,stage):
    c=x['cfg']
    z=x['window'] if stage=='main' else x['start']
    ids={i for i,v in x['vs'].items() if
         (stage=='all' or (v['start']>=x['window'])==(stage=='main'))}
    rqs={i:x['rqs'][i] for i in ids}
    vs={i:x['vs'][i] for i in ids}
    req=list(rqs.values())
    remote=[r for r in req if not r['local']]
    local=[r for r in req if r['local']]
    out=sum(r['y'] for r in req)
    sec=(max(r['end'] for r in req)-z)/NS
    b=sum(r['bytes'] for r in remote)
    rx=area([iv for r in remote for iv in r['rx']])
    gaps=[]
    for i,v in vs.items():
        gaps.extend((b-a)/1e6 for a,b in zip(v['tokens'],v['tokens'][1:]))
    s=dict(arm=a,stage=stage,mode=c['mode'],design=c.get('design','profile'),
        reserve=c.get('reserve',0),done=len(req),lanes=len({r['lane'] for r in req}),
        tokens=out,seconds=sec,tps=out/sec,local=len(local),remote=len(remote),
        bytes=b,rx_s=rx,gbps=b*8/NS/rx if rx else 0,duty=rx/sec,
        wire_floor_s=b*8/NS/c.get('rate',1) if c.get('rate',1) else None,
        p=sum(r['p'] for r in req),d=sum(r['d'] for r in req),
        extra_p_samples=sum(max(0,r['p_samples']-1) for r in req),
        d_local=sum(r['d'] for r in local),append_local=sum(r['append'] for r in local),
        d_reused=sum(r['d_reused'] for r in local),
        peak=concurrency(req),inflight=sum(r['end']-r['start'] for r in req)/NS/sec,
        dt_admit_ms=mean((v.get('reserved',v['d_submit'])-v.get('d_eligible',v['d_submit']))/1e6 for v in vs.values()),
        reasons=dict(sorted(Counter(v['why'] for v in vs.values()).items())),
        qbins=dict(sorted(Counter(v['qbin'] for v in vs.values() if 'table' in v).items())),
        cap=dict(sorted(Counter(r['rate'] for r in remote).items())))
    for k in ('ttft_ms','tpot_ms','latency_ms','worst_ms'):
        y=[r[k] for r in req if r[k] is not None]
        s[k]=mean_or_none(y)
        s[k+'_p95']=quant(y,.95)
        s[k+'_p99']=quant(y,.99)
    s['gaps']=len(gaps)
    for q in (50,95,99,100):s['itl_p'+str(q)]=quant(gaps,q/100)
    for t in (100,200,500,1000):
        s[f'gap{t}']=sum(g>t for g in gaps)
        s[f'req{t}']=sum(r['worst_ms']>t for r in req)
        s[f'excess{t}_s']=math.fsum(max(g-t,0) for g in gaps)/1000
    s['decode_streams']=sum(r['last']-r['first'] for r in req)/NS/sec/2
    waits=0
    for side in ('D0','D1'):
        subset=[r for r in req if r['decode']==side]
        waiting=[(r['queued'],r['ready']) for r in subset if not r['local']]
        ready=[(r['first'] if r['local'] else r['ready'],r['last']) for r in subset]
        waits+=area(waiting+ready)-area(ready)
        s[side+'_peak']=concurrency(subset)
        s[side+'_finish_s']=(max(r['end'] for r in subset)-z)/NS
    s['await_no_ready']=waits/(2*sec)
    both=0
    mixed=[]
    pure=[]
    long=[]
    observed=0
    units=[]
    prev={}
    for d,begin,end,batch,sampled in sorted(x['steps'],key=lambda e:e[2]):
        if not any(i in ids for i in batch):continue
        assert all(i in ids for i in batch)
        already=[i for i in sampled if rqs[i]['first']<end]
        if sampled:units.append(len(sampled))
        sizes=[n for i,n in batch.items() if (rqs[i]['local'] or rqs[i]['d']>1)
               and rqs[i]['first']>=end]
        if sizes and already:both+=1
        if sizes:long.append((end-begin)/1e6)
        for i in sampled:
            if i in prev:
                g=(end-prev[i])/1e6
                (mixed if sizes else pure).append(g)
                observed+=1
            prev[i]=end
    assert sum(units)==out and observed==len(gaps)
    s.update(mixed_steps=both,prompt_steps=len(long),prompt_sum_s=sum(long)/1000,
        sample_steps=len(units),batch=out/len(units),max_batch=max(units),
        mixed_gaps=len(mixed),pure_gaps=len(pure),mixed_ms=mean_or_none(mixed),pure_ms=mean_or_none(pure),
        mixed_gt200=sum(g>200 for g in mixed),pure_gt200=sum(g>200 for g in pure),
        mixed_sum_s=sum(mixed)/1000,pure_sum_s=sum(pure)/1000)
    return s


def main(base=ROOT):
    out=base/'study'
    plans=defaultdict(dict)
    data=[]
    detail=[]
    numeric=[]
    arms=set()
    with tempfile.TemporaryDirectory() as d:
        root=Path(d)
        finished={}
        tables=profile_tables(base,finished)
        for folder in batches(base):
            for a,x in load(folder).items():
                assert a not in arms
                arms.add(a)
                mode=x['cfg']['mode']
                if mode=='profile':
                    verify_cal(a,x,read(folder/a/'result.json'))
                if mode=='correctness':
                    numeric.extend(verify_numeric(x,read(folder/a/'extra.json')))
                    continue
                verify_plan(a,x,plans[x['cfg'].get('start_from','window')])
                if mode in ('dynamic','literal','paper','aligned'):
                    # A calibration performed later cannot be used to validate
                    # this request. Both clocks are on the same D host.
                    subset={k:v for k,v in tables.items()
                            if finished[k]<x['cfg']['origin'] and k[0]==x['cfg']['profile']}
                    for ref in subset.values():
                        assert ref.get('rate',1)==x['cfg'].get('rate',1)
                        if 'consumer_graph' in ref:
                            assert all(x['cfg'][f]==ref[f] for f in ('consumer_graph','batched_budget','original'))
                    rebuild(root/a,subset)
                route_check(x,root/a)
                stages=['main']
                if x['cfg'].get('design') in ('warm','smoke','probe'):
                    stages+=['first','all']
                for stage in stages:
                    s=summary(a,x,stage)
                    print(a,stage,s['tokens'],round(s['seconds'],3),round(s['tps'],3),
                          'TTFT',round(s['ttft_ms']),'TPOT',round(s['tpot_ms'],2),'D',s['d'],flush=True)
                    data.append(s)
                for i,r in sorted(x['rqs'].items()):
                    v=x['vs'][i]
                    detail.append(dict(id=i,**{k:a for k,a in r.items() if k!='rx'},
                        qbin=v.get('qbin'),work=v.get('work'),score=v.get('table',{}).get('score'),
                        gate_ms=(v.get('reserved',v['d_submit'])-v.get('d_eligible',v['d_submit']))/1e6))
    match_prior(base,plans['window'])
    if plans['origin'] and plans['window']:
        diff={j for (j,k),v in plans['origin'].items() if plans['window'][j,k]!=v}
        assert diff=={8,9,11},diff
    if plans.get('next5'):
        # Each new interval starts after that lane's last original request.
        for (j,k),v in plans['next5'].items():
            prev=plans['window'][j,7 if j<20 else 6][0]
            old,turn=prev.rsplit('-',1)
            assert v[0]==f'{old}-{int(turn)+1+k}'
    serialize(out/'summary.json',data)
    write(out/'requests.csv',detail)
    if numeric:write(out/'before-force.csv',numeric)


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Do not run with -O')
    p=argparse.ArgumentParser()
    p.add_argument('--base',type=Path,default=ROOT)
    main(p.parse_args().base)
