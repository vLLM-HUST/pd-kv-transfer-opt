"""Validate all repetitions and the link to the frozen Dec 28 ShareGPT sample."""
import random
import json
import gzip
import hashlib

def lines(p):
    with gzip.open(p) as f:
        for l in f:
            yield json.loads(l)

def compare(root, cases):
    prior=root.parent/'2026-12-28-ride-ppd'/'raw'/'out'/'stable1r000'
    prev=json.loads((prior/'case.json').read_bytes())
    previous={(e['session'],e['turn']):e for e in lines(prior/'requests.jsonl.gz')}
    lanes={e['rid']:e['lane'] for e in lines(prior/'events.jsonl.gz') if e['event']=='route'}
    assert len(previous)==452 and len(lanes)==452
    modified=set(random.Random(42).sample(range(100),25))
    plans={}
    for meta in cases:
        w=meta['work']
        plan=meta['plan']
        assert plan==plans.setdefault(w,plan)
        for i,s in enumerate(plan):
            for k,t in enumerate(s['turns'],1):
                row=previous[i,k]
                assert (row['seed'],row['target'],lanes[row['id']])==(t['seed'],t['y'],s['lane'])
                if k==1:
                    assert abs(s['arrival']-(row['planned']-prev['origin']))<=1
                if w=='W2' and k==1 and i in modified:
                    assert row['add']+3072==t['add'] and 'extension' in s
                else:
                    assert (row['add'],row['added'])==(t['add'],t['added'])
    data=[]
    for w,p in sorted(plans.items()):
        extended=[i for i,u in enumerate(p) if 'extension' in u]
        assert set(extended)==(modified if w=='W2' else set())
        assert len({u['extension'] for u in p if 'extension' in u})==len(extended)
        v=[u for u in p if u['long']]
        data.append(dict(work=w,first_tokens=sum(u['turns'][0]['add'] for u in p),
                     max_context=max(sum(t['add']+t['y'] for t in u['turns']) for u in p),
                     add_later=sum(t['add'] for u in p for t in u['turns'][1:]),
                     long_sessions=len(v),long_requests=sum(len(u['turns']) for u in v),
                     long_out=sum(t['y'] for u in v for t in u['turns']),
                     extended=' '.join(map(str,extended)),
                     arrival_last_s=p[-1]['arrival']/1e9,
                     sha256=hashlib.sha256(json.dumps(p,sort_keys=True).encode()).hexdigest()))
    return data
