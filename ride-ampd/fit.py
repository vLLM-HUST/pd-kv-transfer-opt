"""TP1 piecewise affine measurements. No fit to the final replay."""
from collections import defaultdict
from statistics import median,mean
import json
import sys
from pathlib import Path
from evidence import read,audit,index
try:
    from policy import Model
except ImportError:
    from ride_ppd.policy import Model


def error(rows):
    dif=[abs(r['pred_ms']-r['actual_ms']) for r in rows]
    return dict(n=len(dif),mae_ms=mean(dif),
                wape_pct=sum(dif)/sum(r['actual_ms']for r in rows)*100,
                median_ape_pct=median(abs(r['pred_ms']/r['actual_ms']-1)*100 for r in rows))


def fit(directory):
    audit(directory)
    rows,events,case=read(directory)
    assert case['op']=='profile'
    idx=index(events)
    workload={r['id']:r for r in rows}
    samples=defaultdict(list)
    checks=[]
    for b in events:
        if b['event']!='batch':continue
        if not b['pf']:
            if b['dec'] and all(workload[r]['group']=='decode' for r in b['dec']):
                samples['decode',0,len(b['dec'])].append(b['ms'])
            continue
        if b['dec']:continue
        rid,=b['pf']
        r=workload[rid]
        j=idx[rid]['route'][0]['worker']
        if j!=b['inst']:continue
        if r['group']=='fit':
            samples['pre',r['hist'],b['nt']].append(b['ms'])
        elif r['group'] in ('holdout','linktest'):
            checks.append(dict(id=rid,kind='pre',worker=j,h=r['hist'],n=r['add'],actual_ms=b['ms']))
    for r in rows:
        if r['group'] not in ('linkfit','linktest'):continue
        rid=r['id']
        es=idx[rid]
        history=r['turn']==2
        direction='history' if history else 'increment'
        side='D' if history else 'P'
        def pair(k):
            return next(e for e in es[k] if e['src'].startswith(side))
        stage=next(x for x in es['stage'] if x['inst'].startswith(side))
        s,rx=pair('send'),pair('recv')
        load=next(x for x in es['load'] if x['inst']==rx['inst'])
        n=s['hi']-s['lo']
        # Non-overlapping: source staging, TX through RX, destination materialization.
        # Legacy host spans are retained only for replaying earlier pilots.
        export=(stage['ns']-stage.get('locked',stage['begin']))/1e6
        if 'copy_ms' in stage:
            export=stage['copy_ms']+(stage['ns']-stage['dma_end'])/1e6
        cost=export+((rx['end']-s['begin'])+(load['ns']-load['begin']))/1e6
        if 'copy_ms' not in stage and 'locked' not in stage:
            cost=((stage['ns']-stage['begin'])+(rx['end']-s['begin'])+(load['ns']-load['begin']))/1e6
        if r['group']=='linkfit':samples[direction,0,n].append(cost)
        else:checks.append(dict(id=rid,kind=direction,worker=s['inst'],h=0,n=n,actual_ms=cost))
    doc=dict(pre={},decode={},history={'0':0.},increment={'0':0.})
    for (k,h,n),values in sorted(samples.items()):
        if k=='pre':
            assert len(values)==2
            doc[k].setdefault(str(h),{})[str(n)]=median(values)
        else:doc[k][str(n)]=median(values)
    assert len(doc['pre'])==6
    if len(doc['pre']['0'])==17:
        grid=[8,12,16,24,32,48,64,96,128,160,192,200,208,256,512,1024,1920]
        for v in doc['pre'].values():
            assert sorted(map(int,v))==grid
            v['2048']=v.pop('1920')
        doc.update(graphs=grid[:-1]+[2048],max_take=1920)
    else:
        # Earlier pilot, prior to accounting for graph padding, for audit only.
        for k,v in doc['pre'].items():
            assert len(v)==10
            doc['pre'][k]={str(int(n)-int(int(k)>0)):t for n,t in v.items()}
    assert len(doc['history'])==len(doc['increment'])==7
    predictor=Model(doc)
    for x in checks:
        x['pred_ms']=predictor.pre(x['h'],x['n'],x['worker'].startswith('P')) if x['kind']=='pre' else predictor.kv(x['n'],x['kind'])
    return doc,checks


if __name__=='__main__':
    doc,checks=fit(sys.argv[1])
    for k in ('pre','history','increment'):
        print(k,error([x for x in checks if x['kind']==k]))
    Path(sys.argv[2]).write_bytes((json.dumps(doc,sort_keys=True,indent=2)+'\n').encode())
