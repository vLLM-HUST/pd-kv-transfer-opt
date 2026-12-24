"""Cache I/O and attribution from observed intervals, without summing overlaps."""
from collections import Counter,defaultdict
from statistics import mean,median
from evidence import ROOT,records,read,batches,load,quant,write,serialize,NS,area
from session_audit import events
from analyze import summary
from pathlib import Path


def per_arm(a,x,ev):
    # Model-rank time. Use union per TP pair, not sum of both ranks.
    spans=defaultdict(list)
    durations=defaultdict(list)
    row=dict(arm=a)
    for i,v in x['vs'].items():
        for role in 'PD':
            for e in ev[i,role]:
                spans[e['instance']].append((e['begin'],e['ts_ns']))
                # Median per TP rank for matched page count.
                if e['pages']==1:
                    durations[role+'_'+e['event'][8:]].append((e['ts_ns']-e['begin'])/1e6)
    for k in ['P0','P1','D0','D1']:
        row[k+'_io_union_s']=area(spans[k])
    for k in ['P_get','P_put','D_get','D_put']:
        v=durations[k]
        row[k+'_rank_n']=len(v)
        row[k+'_rank_median_ms']=median(v) if v else None
        row[k+'_rank_p95_ms']=quant(v,.95)
    # Link each old Decode stream to the interval between two consecutive
    # worker samples on its D. Exclude initial prompt time entirely.
    mix=defaultdict(list)
    pending=defaultdict(list)
    last={}
    for d,begin,end,batch,sampled in sorted(x['steps'],key=lambda step:step[2]):
        local=any(x['rqs'][i]['local'] and end<=x['rqs'][i]['first'] for i in batch)
        if local:pending[d].append(end)
        for i in sampled:
            if i in last:
                lo=last[i]
                has_prompt=bool(pending[d] and pending[d][-1]>lo)
                io=area([(max(t,lo),min(u,end)) for t,u in spans[d] if u>lo and t<end])
                mix[has_prompt,io>0].append(((end-lo)/1e6,io*1000))
            last[i]=end
    metrics=[]
    for (pref,io),vs in sorted(mix.items()):
        times,occupied=zip(*vs)
        metrics.append(dict(arm=a,local_prompt=pref,snapshot_io=io,gaps=len(times),
            mean_ms=mean(times),p99_ms=quant(times,.99),gt200=sum(t>200 for t in times),
            mean_overlap_ms=mean(occupied)))
    assert sum(r['gaps']for r in metrics)==sum(r['y']-1 for r in x['rqs'].values())
    return row,metrics


def main():
    stats=[];gaps=[];grid=defaultdict(dict)
    for b in batches():
        names=read(b/'D.json')['arms']
        if not all(read(b/a/'config.json').get('cache_v2')for a in names):continue
        if read(b/names[0]/'config.json')['mode']=='correctness':continue
        arms=load(b)
        ev=events(b,arms)
        for a,x in arms.items():
            if x['cfg']['mode']=='profile':
                f=read(b/a/'result.json')
                r=grid[f['dest'],f['qps']]
                for v in x['rqs'].values():
                    if not v['k']:continue
                    assert (v['p'],v['d'])==((0,1025) if v['local'] else (2048,1))
                r[f['config']]=f['turn2']
                continue
            s,gs=per_arm(a,x,ev)
            stats.append(s)
            gaps+=gs
    out=ROOT/'study/session'
    write(out/'io.csv',stats)
    write(out/'gaps.csv',gaps)
    scores=[]
    for (table,q),r in sorted(grid.items()):
        p,d=r['2P_2D'],r['2P_2pD']
        assert p['count']==d['count']
        a,b='avg_ttft_ms','avg_tpot_ms'
        scores.append(dict(table=table,qps=q,pairs=p['count'],P_ttft=p[a],D_ttft=d[a],
            P_tpot=p[b],D_tpot=d[b],score=2-d[a]/p[a]-d[b]/p[b]))
    write(out/'calibration.csv',scores)


if __name__=='__main__':main()
