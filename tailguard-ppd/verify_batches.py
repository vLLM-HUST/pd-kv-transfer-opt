"""CPU verification of concurrent, pre-force forward paths vs full recomputations."""
from collections import Counter,defaultdict
from itertools import combinations
from evidence import ROOT, batches, load, read, records, write


def verify(folder, arm, x):
    calls=x['vs']
    pairs=read(folder/arm/'extra.json')
    assert len(calls)==2*len(pairs)==len({e[k] for e in pairs for k in ('test','ref')})
    cfg=x['cfg']
    # The first arm owned the original namespace. All repeats used new keys.
    assert (arm=='checkgroup' or cfg['isolate_keys']) and not cfg['audit']
    rows={}
    for e in pairs:
        i,j=e['test'],e['ref']
        a,b=calls[i],calls[j]
        assert b['why']=='full_reference'
        assert all(a[k]==b[k] for k in ('digest','input_tokens','target_sha','target_tokens','decode','original_k'))
        assert x['rqs'][j]['d']==a['input_tokens']
        assert e['n']==a['target_tokens'] and e['zeros']==e['reference_zeros']==0
        assert sorted(set(e['disagree']))==e['disagree']
        assert all(0<=v<e['n'] for v in e['disagree'])
        assert bool(e['disagree'])==(e['pre_force_sha']!=e['reference_sha'])
        key=i[len(arm)+1:]
        assert key not in rows
        rows[key]=dict(arm=arm,request=key,phase=cfg['phase'],salt=cfg['salt'],
            prompt=a['digest'],target=a['target_sha'],n=e['n'],reference=e['reference_sha'],
            test=e['pre_force_sha'],diff=len(e['disagree']),positions=' '.join(map(str,e['disagree'])))
    return rows


def release(folder, arms):
    lookup={r['d_id']:(a,r) for a,x in arms.items() for r in x['vs'].values()}
    usage=defaultdict(Counter)
    for e in records(folder/'events-D.jsonl.gz'):
        if e['event'] not in ('schedule','sparse_release'): continue
        ids=[e['request']] if 'request' in e else list(e['scheduled'])
        if not ids:continue
        rs=[lookup[i.split('-0-')[0]] for i in ids]
        arm,=set(a for a,r in rs)
        x=arms[arm]
        stage='forward' if x['cfg']['mode']=='correctness' else ('main' if e['ts_ns']>=x['window'] else 'prep')
        if stage=='forward' and rs[0][1]['why']=='full_reference':stage='reference'
        z=usage[arm,stage,e['instance']]
        if e['event']=='sparse_release':
            z['released']+=e['count']
            z['release_calls']+=1
        elif 'free_blocks' in e:
            z['min_free']=min(z.get('min_free',10**6),e['free_blocks'])
            z['steps']+=1
            z[e.get('stream_stage','native')]+=1
            if any(v>=4096 for v in e['scheduled'].values()):z['two_pages']+=1
            if e.get('stream_stage')=='park':
                assert x['cfg']['phase']=='separate'
            if e.get('stream_stage')=='small':
                assert x['cfg']['phase']=='small'
                assert sum(e['scheduled'].values())<=512
    fields='min_free steps native admit park drain fill join priority small two_pages released release_calls'.split()
    for (a,stage,d),values in sorted(usage.items()):
        yield dict(arm=a,stage=stage,instance=d,**{k:values[k] for k in fields})


def main():
    gs={}
    mem=[]
    for b in batches():
        def applies(a):
            cfg=read(b/a/'config.json')
            return cfg.get('grouped') or 'phase' in cfg and cfg['design'] in ('warm','cold')
        if not any(map(applies,read(b/'D.json')['arms'])):continue
        arms=load(b)
        for a,x in arms.items():
            if x['cfg'].get('grouped'):
                gs[a]=verify(b,a,x)
        mem.extend(release(b,arms))
    write(ROOT/'study'/'memory.csv',mem)
    write(ROOT/'study'/'parallel-forward.csv',[v for a in sorted(gs) for v in gs[a].values()])
    diffs={a:{(key,k) for key,y in g.items() for k in y['positions'].split()} for a,g in gs.items()}
    pair=[]
    for a,b in combinations(sorted(gs),2):
        x,y=gs[a],gs[b]
        if x.keys()!=y.keys() or any(x[k]['prompt']!=y[k]['prompt'] for k in x):continue
        assert all(x[k]['target']==y[k]['target'] and x[k]['n']==y[k]['n'] for k in x)
        pair.append(dict(a=a,b=b,requests=len(x),tokens=sum(r['n'] for r in x.values()),
            same_reference=sum(x[k]['reference']==y[k]['reference'] for k in x),
            same_test=sum(x[k]['test']==y[k]['test'] for k in x),
            diff_a=len(diffs[a]),diff_b=len(diffs[b]),same_diff=len(diffs[a]&diffs[b])))
    write(ROOT/'study'/'parallel-pairs.csv',pair)
    for pair_names in [('checknative','checkholes'),('checkgroup','checkpark')]:
        r,=[e for e in pair if {e['a'],e['b']}==set(pair_names)]
        assert r['requests']==r['same_reference']==r['same_test']==12 and r['tokens']==738
    print('Verified',len(gs),'concurrent vs full-forward tests and',len(mem),'memory windows.')


if __name__=='__main__':
    main()
