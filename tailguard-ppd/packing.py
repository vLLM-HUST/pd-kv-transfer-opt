"""Measure the interaction of 2,048-token recurrent boundaries and the batch cap.

These counts describe actual steps, not a simulation of how long another
scheduler would take. The counterfactual capacity only tests arithmetic fit.
"""
from collections import Counter,defaultdict
import math
from statistics import median
from evidence import ROOT,batches,load,read,write

PAGE=2048


def measure(x):
    req=x['rqs']
    steps=[]
    seen=Counter()
    last={}
    for side,b,t,bt,sample in sorted(x['steps'],key=lambda step:step[2]):
        new=[i for i in bt if t<=req[i]['first'] and (req[i]['local'] or req[i]['d']>1)]
        old=[i for i in bt if t>req[i]['first']]
        assert all(bt[i]==1 for i in old)
        old_samples=[i for i in sample if i in last]
        assert set(old)==set(old_samples)
        had=[i for i in new if req[i]['d']-seen[i]>=2*PAGE and bt[i]==PAGE]
        row=dict(side=side,ns=t,ms=(t-b)/1e6,issued=sum(bt.values()),old=len(old),
                 incoming=len(new),prefill=sum(bt[i] for i in new),unfilled_2pages=len(had),
                 culprit=had[0] if len(had)==1 else None,
                 pos=sum((req[i]['d']-seen[i]) for i in had),
                 gap_over200=sum(t-last[i]>200000000 for i in old))
        for i in sample:last[i]=t
        for i in bt:
            if t<=req[i]['first']:seen[i]+=bt[i]
        steps.append(row)
    assert all(seen[i]==r['d'] for i,r in req.items())
    return steps


def run():
    rows=[]
    for f in batches():
        todo=[a for a in read(f/'D.json')['arms'] if read(f/a/'config.json').get('design') in ('warm','cold')]
        if not todo:continue
        for a,x in load(f).items():
            if a not in todo:continue
            cfg=x['cfg']
            cap=cfg.get('batched_budget',4096)
            steps=measure(x)
            for label,origin in [('main',x['window'])]+([('all',x['start'])] if x['window']-x['start']>1e6 and cfg.get('design')=='warm' else []):
                samples=[v for v in steps if v['ns']>=origin]
                assert all(0<v['issued']<=cap for v in samples)
                for side in ('D0','D1','both'):
                    t=[s for s in samples if side=='both' or s['side']==side]
                    inp=[s for s in t if s['incoming']]
                    mixed=[s for s in inp if s['old']]
                    half=[s for s in mixed if s['incoming']==1 and s['unfilled_2pages']==1
                          and s['prefill']==PAGE and s['issued']==s['old']+PAGE]
                    rows.append(dict(arm=a,stage=label,side=side,cap=cap,steps=len(t),
                        max_tokens=max(v['issued'] for v in t),pre_steps=len(inp),
                        mixed_steps=len(mixed),input_positions=sum(v['prefill'] for v in inp),
                        sum_pre_ms=sum(v['ms'] for v in inp),
                        full_steps=sum(v['prefill']>=2*PAGE for v in inp),
                        single_page_long_mixed=len(half),
                        affected_requests=len({v['culprit'] for v in half}),
                        old_median=median([v['old'] for v in half]) if half else None,
                        exposed_intervals=sum(v['old'] for v in half),
                        exposed_gt200=sum(v['gap_over200'] for v in half),
                        one_page_ms=sum(v['ms'] for v in half),
                        old_gt200=sum(v['gap_over200'] for v in t)))
    write(ROOT/'study/packing.csv',rows)
    print(len(rows),'packing groups')


if __name__=='__main__':
    run()
