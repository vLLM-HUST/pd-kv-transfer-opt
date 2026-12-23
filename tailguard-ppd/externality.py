"""Identify which turn pays for a co-scheduled D prefill.

The current sample's worker gap is between consecutive instrumented forward
steps that actually generate a token for the same existing request. A mixed
sample need not imply that the whole interval was caused by the prefill.
"""
from collections import Counter,defaultdict
from statistics import mean
from evidence import ROOT,batches,load,read,write,serialize


def breakdown(x):
    r=x['rqs']
    who={i:v['k'] for i,v in r.items()}
    seen={}
    gaps=defaultdict(list)
    for side,begin,t,batch,sampled in sorted(x['steps'],key=lambda item:item[2]):
        newcomers=[i for i in batch if r[i]['first']>=t and (r[i]['local'] or r[i]['d']>1)]
        for i in sampled:
            if i in seen:
                old=seen[i]
                gaps[i].append(dict(mixed=bool(newcomers),device_ms=(t-old)/1e6))
            seen[i]=t
    out=[]
    for k in sorted(set(who.values())):
        req=[i for i in r if who[i]==k]
        all_gaps=[e for i in req for e in gaps[i]]
        assert len(all_gaps)==sum(r[i]['y']-1 for i in req)
        row=dict(turn=k+1,requests=len(req),gaps=len(all_gaps),
                 mean_ttft_ms=mean(r[i]['ttft_ms'] for i in req),
                 mean_tpot_ms=mean(r[i]['tpot_ms'] for i in req),
                 client_gt200=sum(r[i]['worst_ms']>200 for i in req))
        for q in (100,200,500):
            row[f'device_gt{q}']=sum(e['device_ms']>q for e in all_gaps)
            row[f'mixed_gt{q}']=sum(e['device_ms']>q and e['mixed'] for e in all_gaps)
            row[f'victims_gt{q}']=sum(any(e['device_ms']>q and e['mixed'] for e in gaps[i]) for i in req)
        out.append(row)
    return out


def run(base=ROOT):
    rows=[]
    profiles={}
    for d in batches(base):
        names=read(d/'D.json')['arms']
        if not any((d/a/'result.json').exists() or a in ('pdfix','dynfix','stfix') for a in names):continue
        for a,x in load(d).items():
            c=x['cfg']
            if c['mode']=='profile':
                dest=c.get('dest','profiles')
                info=(dest,c['workload'],c['qps'])
                profiles.setdefault(info,{})[c['config']]=(a,read(d/a/'result.json'))
            elif a not in ('pdfix','dynfix','stfix'):continue
            for e in breakdown(x):
                rows.append(dict(arm=a,**e))
    cells=[]
    for key,pair in sorted(profiles.items()):
        name,p=pair['2P_2D']
        alt,d=pair['2P_2pD']
        for field in ('arrival','seed','t1','t2','workload','qps','success_rate'):
            assert p[field]==d[field],(key,field)
        t=p['turn2'];u=d['turn2']
        score=2-u['avg_ttft_ms']/t['avg_ttft_ms']-u['avg_tpot_ms']/t['avg_tpot_ms']
        cells.append(dict(folder=key[0],work=key[1],qps=key[2],pd=name,local=alt,n=t['count'],
                          pd_ttft_ms=t['avg_ttft_ms'],d_ttft_ms=u['avg_ttft_ms'],
                          pd_tpot_ms=t['avg_tpot_ms'],d_tpot_ms=u['avg_tpot_ms'],score=score))
    write(base/'study/turns.csv',rows)
    write(base/'study/cells.csv',cells)
    for k in (1,2):
        for path in ('P','D'):
            z=[r for r in rows if r['turn']==k and r['arm'] in [f'agrid{j}{path}' for j in range(3)]]
            print('turn',k,path, {x:sum(e[x] for e in z) for x in (
                'requests','client_gt200','device_gt200','mixed_gt200','victims_gt200')})


if __name__=='__main__':
    run()
