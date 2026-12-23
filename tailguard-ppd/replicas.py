"""Validate alternative execution on complete replicas, including the P site.

Each API completion is associated with one worker instance only. The original
pair index and lane plan stay in the request, but there is no remote KV ticket.
"""
from collections import Counter,defaultdict
from statistics import mean
from evidence import ROOT,NS,batches,check,records,read,write,quant
from analyze import concurrency


def process(d,prior,checks):
    check(d)
    names=read(d/'D.json')['arms']
    rows={a:list(records(d/a/'client.jsonl.gz')) for a in names}
    seen={r['id']:r for vs in rows.values() for r in vs if 'id' in r}
    index={r['d_id']:i for i,r in seen.items()}
    assert len(seen)==len(index)
    work=defaultdict(list);sched=defaultdict(list);samples=defaultdict(list)
    def rid(k):
        return index[k.split('-0-')[0]]
    phases=defaultdict(list)
    for role in 'PD':
        targets={i for i,r in seen.items() if r['whole_site']==role}
        fb=list(records(d/('feedback-'+role+'.jsonl.gz')))
        assert Counter((e['request_id'],e['rank'])for e in fb)==Counter((i,k) for i in targets for k in (0,1))
        for e in fb:
            v=seen[e['request_id']]
            assert e['instance']==v['executor']
            assert e['input_tokens_checked']==v['target_tokens']-1
            assert e['all_consumed_tokens_match'] and not e['input_token_mismatches']
        for e in records(d/('events-'+role+'.jsonl.gz')):
            assert e['event'] not in ('sent','received','restored','queued')
            if e['event']=='schedule':
                for k,n in e['scheduled'].items():
                    i=rid(k)
                    assert i in targets and e['instance']==seen[i]['executor']
                    sched[i].append(n)
                    phases[i].append(e.get('stream_stage','native'))
            if e['event']=='sample_step':
                group={rid(k):n for k,n in e['batch'].items()}
                for i,n in group.items():
                    assert e['instance']==seen[i]['executor'] and i in targets
                    work[i].append((e['step_ns'],n))
                for i in e['requests']:
                    assert i in group
                    samples[i].append(e['step_ns'])
    for a,rr in rows.items():
        vs=[v for v in rr if 'id' in v]
        c=read(d/a/'config.json')
        seq=defaultdict(list)
        for v in vs:
            i=v['id'];j,k=v['features']['lane'],v['k']
            seq[j].append(v)
            role='P' if c['mode']=='whole_p' or j//2%2==int(c['mode']=='replicas') else 'D'
            assert role==v['whole_site'] and v['executor']==role+str(j%2)
            assert 'p_id' not in v and v['local'] and v['state']=='done'
            old=prior[j,k]
            assert i[len(a):]==old['id'][len('cdyn'):]
            assert v['features']['original']==old['features']['original']
            if c.get('original'):assert v['features']['original']==v['digest']
            assert v['features']['gap']==old['features']['gap']
            assert all(v[f]==old[f] for f in ('input_tokens','target_tokens','target_sha','decode'))
            assert [n for _,n in work[i]]==sched[i]
            if c['phase']=='separate':
                assert all(t in ('park','drain') for t in phases[i])
                assert all(t=='drain' for t in phases[i][-v['target_tokens']:])
                assert all(n==1 for n in sched[i][-v['target_tokens']:])
                assert all(t=='park' for t in phases[i][:-v['target_tokens']])
            else:
                assert all(t=='native' for t in phases[i])
            ss=samples[i]
            assert len(ss)==len(v['tokens'])==v['target_tokens'] and ss==sorted(ss)
            assert all(s<=t for s,t in zip(ss,v['tokens']))
            assert [t for t,_ in work[i][-len(ss):]]==ss
            assert all(n==1 for t,n in work[i] if t>ss[0])
            v['prompt']=sum(n for t,n in work[i] if t<=ss[0])
            assert 0<v['prompt']<=v['input_tokens']
            if c.get('fresh_turns'):assert v['prompt']==v['input_tokens']
        full=c['design']=='cold'
        if full:
            assert len(seq)==30 and len(vs)==230
            assert sum(v['target_tokens'] for v in vs)==13400
        for j,r in seq.items():
            assert [v['k']for v in r]==list(range(len(r)))
            for v,u in zip(r,r[1:]):
                if full or u['k']>1:assert (u['start']-v['end'])/NS>=u['features']['gap']-.005
        if a.startswith('checksite'):continue
        begin,=[r['window']for r in rr if 'window'in r]
        vs=[v for v in vs if v['start']>=begin]
        def stats(subset):
            n=sum(v['target_tokens'] for v in subset)
            s=(max(v['end'] for v in subset)-begin)/NS
            g=[(b-a)/1e6 for r in subset for a,b in zip(r['tokens'],r['tokens'][1:])]
            return dict(n=len(subset),lanes=len({r['features']['lane'] for r in subset}),
                peak=concurrency(subset),tokens=n,seconds=s,tps=n/s,
                p=sum(v['prompt']for v in subset if v['whole_site']=='P'),
                d=sum(v['prompt']for v in subset if v['whole_site']=='D'),
                ttft_ms=mean((v['tokens'][0]-v['start'])/1e6 for v in subset),
                tpot_ms=mean((v['end']-v['tokens'][0])/1e6/(v['target_tokens']-1) for v in subset if v['target_tokens']>1),
                itl_p99=quant(g,.99),gap200=sum(x>200 for x in g),
                itl_max=max(g),to_p=sum(r['input_tokens'] for r in subset if r['whole_site']=='P'),
                from_p=sum(r['target_tokens'] for r in subset if r['whole_site']=='P'),
                ttft10_gap200=sum(r['tokens'][0]-r['start']<=10*NS and
                    all(y-x<=200000000 for x,y in zip(r['tokens'],r['tokens'][1:])) for r in subset),
                req200=sum(any(y-x>200000000 for x,y in zip(v['tokens'],v['tokens'][1:])) for v in subset),
                gate_ms=mean((v['d_submit']-v['d_eligible'])/1e6 for v in subset))
        yield dict(arm=a,design=c['design'],site='all',**stats(vs))
        for ex in sorted({r['executor']for r in vs}):
            yield dict(arm=a,design=c['design'],site=ex,**stats([r for r in vs if r['executor']==ex]))
    if any(i.startswith("checksitekeep") for i in names):
        seen_ids=set()
        for e in read(d/'producer-comparison.json'):
            v=seen[e['test']]
            ref=seen[e['ref']]
            assert ref['input_tokens']==ref['prompt']
            assert all(v[k]==ref[k] for k in ('executor','k','input_tokens','target_tokens','target_sha','digest'))
            assert v['target_tokens']==e['n'] and e['zeros']==e['ref_zeros']==0
            assert bool(e['disagree'])==(e['test_sha']!=e['ref_sha'])
            checks.append(dict(id=v['id'],executor=v['executor'],n=e['n'],k=v['k'],
                full=ref['prompt'],cached=v['prompt'],different=len(e['disagree'])))
            seen_ids.update((e['test'],e['ref']))
        assert seen_ids==set(seen)


if __name__=='__main__':
    prior={(r['features']['lane'],r['k']):r for r in records(ROOT/'raw/coldPPD/cdyn/client.jsonl.gz') if 'id' in r}
    checks=[]
    rows=[v for d in batches(whole=True) for v in process(d,prior,checks)]
    for r in rows:
        if r['site']=='all':print(r['arm'],r['tokens'],round(r['seconds'],3),round(r['tps'],3))
    if rows:write(ROOT/'study/replicas.csv',rows)
    if checks:write(ROOT/'study/replica-check.csv',checks)
