"""Wall-clock and request views of the service tradeoff. No imputed SLOs.

Active output spans and worker intervals are two overlapping measurements.
Only disjoint busy components within the same clock are summed.
"""
from collections import defaultdict
from statistics import mean
from evidence import ROOT,NS,area,batches,load,read,write,quant


def per_side(x, req, d, z):
    vs=x['vs']
    sub={i:r for i,r in req.items() if r['decode']==d}
    finish=max(r['end'] for r in sub.values())
    dur=(finish-z)/NS
    steps=defaultdict(list)
    observed=0
    for dd,b,e,batch,sampled in x['steps']:
        if dd!=d or not any(i in sub for i in batch): continue
        assert all(i in sub for i in batch)
        pre=any((sub[i]['local'] or sub[i]['d']>1) and e<=sub[i]['first'] for i in batch)
        old=any(e>sub[i]['first'] for i in sampled)
        kind=('both' if old else 'pre') if pre else 'gen'
        steps[kind].append((b,e))
        observed+=len(sampled)
    assert observed==sum(r['y'] for r in sub.values())
    busy=area([u for v in steps.values() for u in v])
    streams=[(r['first'],r['last']) for r in sub.values()]
    inflight=[(vs[i]['d_submit'],r['end']) for i,r in sub.items()]
    waiting=[(vs[i].get('d_eligible',vs[i]['d_submit']),vs[i].get('reserved',vs[i]['d_submit'])) for i in sub]
    overlap=sum(area(v) for v in steps.values())-busy
    pending=[(r['queued'],r['ready']) for r in sub.values() if r['queued']]
    def occ(iv):
        return sum(b-a for a,b in iv)/NS/dur
    return dict(side=d,n=len(sub),tokens=observed,finish_s=dur,prompt=sum(r['d'] for r in sub.values()),
        busy_s=busy,busy_share=busy/dur,step_overlap_s=overlap,
        **{k+'_s':area(steps[k]) for k in ('pre','both','gen')},
        **{k+'_steps':len(steps[k]) for k in ('pre','both','gen')},
        emitting_s=area(streams),emitting_share=area(streams)/dur,streams=occ(streams),
        submitted=occ(inflight),outside=occ(waiting),handing_off=occ(pending),
        peak_submitted=max(sum(a<=t<b for a,b in inflight) for t,_ in inflight))


def service(a,stage,x):
    z=x['window'] if stage=='main' else x['start']
    vs=x['vs']
    req={i:r for i,r in x['rqs'].items() if r['start']>=z}
    secs=(max(r['end'] for r in req.values())-z)/NS
    out=sum(r['y'] for r in req.values())
    gaps=[(t1-t0)/1e6 for i in req for t0,t1 in zip(vs[i]['tokens'],vs[i]['tokens'][1:])]
    assert len(gaps)==out-len(req)
    stream=[(vs[i]['tokens'][-1]-vs[i]['tokens'][0])/1e6 for i in req]
    assert abs(sum(gaps)-sum(stream))<1e-4
    head=dict(arm=a,stage=stage,n=len(req),tokens=out,seconds=secs,tps=out/secs,
              ttft_ms=mean(r['ttft_ms'] for r in req.values()),
              stream_ms=mean(stream),latency_ms=mean(r['latency_ms'] for r in req.values()),
              p95_latency_ms=quant([r['latency_ms'] for r in req.values()],.95),
              mean_gap_ms=mean(gaps),p99_gap_ms=quant(gaps,.99),
              p50_worst_ms=quant([r['worst_ms'] for r in req.values()],.5),
              p95_worst_ms=quant([r['worst_ms'] for r in req.values()],.95))
    sides=[dict(arm=a,stage=stage,**per_side(x,req,d,z)) for d in ('D0','D1')]
    rows=[]
    # Report a range, not a single chosen latency definition.
    for threshold in (50,100,200,500,1000):
        clean=[r for r in req.values() if r['worst_ms']<=threshold]
        rows.append(dict(**head,threshold_ms=threshold,matched=len(clean),
            ttft5=sum(r['ttft_ms']<=5000 for r in clean),
            ttft10=sum(r['ttft_ms']<=10000 for r in clean),
            ttft20=sum(r['ttft_ms']<=20000 for r in clean),
            matched_tokens=sum(r['y'] for r in clean),
            slow_gaps=sum(g>threshold for g in gaps),
            slow_time_s=sum(g for g in gaps if g>threshold)/1000,
            slow_share=sum(g for g in gaps if g>threshold)/sum(gaps)))
    return sides,rows


def run():
    sides=[];request=[]
    for d in batches():
        names=read(d/'D.json')['arms']
        ok=[a for a in names if read(d/a/'config.json').get('design') in ('cold','warm')]
        if not ok:continue
        for a,x in load(d).items():
            if a not in ok:continue
            for stage in (['main'] if x['cfg']['design']=='cold' else ['main','all']):
                s,r=service(a,stage,x);sides.extend(s);request.extend(r)
    write(ROOT/'study/occupancy.csv',sides)
    write(ROOT/'study/streams.csv',request)
    print(len(sides)//2,'windows, max step overlap (s)',max(r['step_overlap_s'] for r in sides))


if __name__=='__main__':
    run()
