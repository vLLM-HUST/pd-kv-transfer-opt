"""Measure the real cost of entering D-side prefill and the gaps of existing decodes."""
from collections import Counter,defaultdict
from evidence import NS,ROOT,read,write,serialize,load,batches,quant
from statistics import mean,median


def step_stats(x,ids):
    costs=[]
    last={}
    for d,begin,end,batch,sampled in sorted(x['steps'],key=lambda step:step[2]):
        if not any(i in ids for i in batch):continue
        r=x['rqs']
        assert all(i in ids for i in batch)
        # First step at which a prompt produces an output counts as prefill.
        prompts=[i for i in batch if (r[i]['local'] or r[i]['d']>1) and r[i]['first']>=end]
        old=[i for i in sampled if i in last]
        gaps=[(end-last[i])/1e6 for i in old]
        for i in sampled:last[i]=end
        n=sum(batch[i] for i in prompts)
        costs.append(dict(start=begin,end=end,side=d,prefill=n,old=len(old),
            incoming=len(prompts),duration=(end-begin)/1e6,
            largest=max(gaps,default=0),above200=sum(v>200 for v in gaps),
            gap_sum=sum(gaps),excess200=sum(max(0,v-200) for v in gaps)))
    rows=[]
    for group,lo,hi in [('none',0,0),('1-512',1,512),('513-2048',513,2048),
                        ('2049-4096',2049,4096),('4097-4112',4097,4112)]:
        matches=[e for e in costs if lo<=e['prefill']<=hi and e['old']]
        if not matches:continue
        dur=[e['duration'] for e in matches]
        events=sum(e['old'] for e in matches)
        rows.append(dict(prefill=group,steps=len(matches),gaps=events,
            engine_step_min_ms=min(dur),engine_step_p50_ms=median(dur),
            engine_step_p95_ms=quant(dur,.95),
            device_gap_ms=sum(e['gap_sum'] for e in matches)/events,
            device_gt200=sum(e['above200'] for e in matches),
            device_excess_s=sum(e['excess200'] for e in matches)/1000))
    assert sum(r['gaps'] for r in rows)==sum(x['rqs'][i]['y']-1 for i in ids)
    return rows


def decompose(x):
    # Caller-provided LCP includes only previously seen tokens. APC may also
    # share other sessions; report the signed difference rather than clamp it.
    rows=[]
    prev={}
    for i,r in sorted(x['rqs'].items(),key=lambda kv:(kv[1]['k'],kv[1]['lane'])):
        p=prev.get(r['lane'])
        prev[r['lane']]=r
        if not p:continue
        level=min(r['n']-1,r['ctx'])//2048*2048
        if x['cfg'].get('cache_v2'):
            # The session directory supports sub-page hits. Use the actual
            # LCP as benchmark; count an edited branch as residual work.
            level=min(r['n']-1,r['ctx'])
        extra=(r['d']-r['n']+level) if r['local'] else None
        rows.append(dict(arm=r['arm'],id=i,lane=r['lane'],turn=r['k'],side=r['decode'],
            from_local=int(p['local']),to_local=int(r['local']),n=r['n'],out=r['y'],
            logical=r['append'],alignment=r['ctx']-level,ideal_reuse=level,
            realized_reuse=r['d_reused'],relative_to_ideal=extra,
            attention=r['fa'],recurrent=r['ssm'],apc=r['selected'],
            p=r['p'],d=r['d'],bytes=r['bytes'],prev_d=p['d'],chunks=r['chunks'],
            ttft_ms=r['ttft_ms'],tpot_ms=r['tpot_ms'],worst_ms=r['worst_ms']))
    return rows


def run(base=ROOT,selected=None):
    detail=[];steps=[];totals={}
    for d in batches(base):
        arms=[a for a in read(d/'D.json')['arms'] if (d/a/'config.json').exists()
              and read(d/a/'config.json').get('design') in ('warm','cold')]
        if not arms:continue
        for a,x in load(d).items():
            if a not in arms or (selected and a not in selected):continue
            ids={i for i,r in x['rqs'].items() if r['start']>=x['window']}
            rows=decompose(x)
            assert len(rows)==(120 if x['cfg'].get('start_from')=='next5' else 200)
            detail+=rows
            stats=step_stats(x,ids)
            steps.extend([dict(arm=a,**e) for e in stats])
            total={}
            for label,subset in [('all',rows),('short',[r for r in rows if r['logical']<512]),
                        ('first_follow',[r for r in rows if r['turn']==1]),
                        ('later',[r for r in rows if r['turn']>1]),
                        ('P_to_D',[r for r in rows if r['to_local'] and not r['from_local']]),
                        ('D_to_D',[r for r in rows if r['to_local'] and r['from_local']]),
                        ('D_to_P',[r for r in rows if not r['to_local'] and r['from_local']]),
                        ('P_to_P',[r for r in rows if not r['to_local'] and not r['from_local']])]:
                loc=[r for r in subset if r['to_local']]
                summary=dict(n=len(subset),local=len(loc),p=sum(r['p'] for r in subset),
                    d=sum(r['d'] for r in subset),bytes=sum(r['bytes'] for r in subset),
                    append=sum(r['logical'] for r in loc),alignment=sum(r['alignment'] for r in loc),
                    extra=sum(r['relative_to_ideal'] for r in loc),
                    equal=sum(r['relative_to_ideal']==0 for r in loc),
                    d_local=sum(r['d'] for r in loc))
                assert summary['d_local']==summary['append']+summary['alignment']+summary['extra']
                total[label]=summary
            totals[a]=total
            print(a,total['all']['d'],total['all']['extra'],total['P_to_D']['n'])
    if not selected:
        serialize(base/'study'/'work.json',totals)
        write(base/'study'/'steps.csv',steps)
        write(base/'study'/'transitions.csv',detail)
    return totals


if __name__=='__main__':
    run()
