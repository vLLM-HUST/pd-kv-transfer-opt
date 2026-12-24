"""Source service observations for the no-WAN-KV architecture screen.
Only pilot and diagnostic successful requests. No forecast or NPU run.
"""
from collections import defaultdict,Counter
from pathlib import Path
import numpy as np,pandas as pd,sys
from audit import rows,events,de_rid,write,NS

def extract(root,series,arm):
    client=list(rows(root/'client.jsonl.gz'))
    begin,=[e['window_start'] for e in client if 'window_start' in e]
    jobs={e['id']:e for e in client if e.get('start',0)>=begin and e['state']=='done'}
    rev={e['p_id']:i for i,e in jobs.items()}
    accum={i:Counter() for i in jobs}
    db=defaultdict(list)
    pspans=[];loads=defaultdict(list)
    for e in events(root):
        if e['event']!='sample_step':continue
        span=(e['step_ns']-e['begin'])/NS
        if e['instance']=='P0':
            if e['step_ns']<begin:continue
            pspans.append((e['begin'],e['step_ns']))
            b=e['batch']
            for j,num in b.items():
                if de_rid(j) not in rev:continue
                i=rev[de_rid(j)];c=accum[i]
                c['p_equal']+=span/len(b)
                c['p_tokens']+=span*num/sum(b.values())
                c['p_total']+=span
                c['p_input']+=num
                c['p_shared']+=len(b)>1
                c['p_steps']+=1
                c['p_solo']+=span*(len(b)==1)
                loads[i].append((e['begin'],e['step_ns']))
        else:
            if not e['requests'] or e['step_ns']<begin:continue
            db[e['instance']].append((e['begin'],e['step_ns'],tuple(e['requests'])))
    pspans.sort()
    assert all(a[1]<=b[0] for a,b in zip(pspans,pspans[1:]))
    times=[]
    for dev,q in sorted(db.items()):
        prev=(0,0,())
        for start,stop,items in sorted(q):
            assert start>=prev[1]
            dur=(stop-start)/1e6
            for i in items:
                if i not in jobs:continue
                a=accum[i]
                a['d_steps']+=1
                a['d_active']+=dur/1e3/len(items)
                a['d_whole']+=dur/1e3
                if len(items)==1:
                    a['d_alone']+=1
                if i in prev[2]:
                    gap=(stop-prev[1])/1e6
                    if len(prev[2])==len(items)==1:
                        a['d_alone_gaps']+=gap/1000
                        a['d_alone_n']+=1
                else:gap=None
                times.append(dict(id=i,device=dev,position=a['d_steps'],gap_ms=gap,
                      span_ms=dur,peers=len(items),old=len(prev[2]),input=jobs[i]['input_tokens']))
            prev=start,stop,items
    per=[]
    for i,x in jobs.items():
        a=accum[i]
        assert a['d_steps']==x['target_tokens'] and a['p_steps']>0
        spans=sorted(loads[i])
        a['p_span']=(spans[-1][1]-spans[0][0])/NS
        a['stream_span']=(x['tokens'][-1]-x['tokens'][0])/NS
        a['client_tail']=(x['end']-x['tokens'][-1])/NS
        for field in ('d_alone','d_alone_gaps','d_alone_n','p_solo'):a.setdefault(field,0)
        per.append(dict(series=series,arm=arm,id=i,**a))
    t=pd.DataFrame(times)
    t['band']=pd.cut(t.input+t.position,[0,16384,32768,65536,98304,131072,262144],labels=False)
    out=[]
    for signal,qual in [('all', t.index>=0),('solo', (t.peers==1)&(t.old==1)),('batch2',(t.peers==2)&(t.old==2)),('batch34',(t.peers>=3)&(t.old>=3))]:
        for band in [-1]+list(range(6)):
            z=t.loc[qual & (t.position>1) & ((t.band==band) if band>=0 else True)].dropna(subset=['gap_ms'])
            if len(z):
                r=z.groupby('id').gap_ms.mean()
                out.append(dict(series=series,arm=arm,condition=signal,band=band,n=len(z),req=len(r),
                     gap_ms=z.gap_ms.mean(),span_ms=z.span_ms.mean(),gap_10=z.gap_ms.quantile(.1),
                     gap_50=z.gap_ms.median(),gap_90=z.gap_ms.quantile(.9),gap_99=z.gap_ms.quantile(.99),
                     job_50=r.median(),job_90=r.quantile(.9),job_mean=r.mean(),
                     over50=(z.gap_ms>50).sum(),over100=(z.gap_ms>100).sum()))
    return per,out

def main():
    base,out=map(Path,sys.argv[1:3])
    req=[];curves=[]
    for series,root in [('pilot',base),('diag',base/'diagnosis')]:
        for arm in 'AB':
            a,b=extract(root/arm,series,arm)
            req+=a;curves+=b
    t=pd.DataFrame(req)
    j=pd.read_csv(out/'joined.csv')
    z=t.merge(j,on=['series','arm','id'],validate='1:1')
    assert len(z)==len(t)==len(j)
    assert np.allclose(z.p_runner_s,z.p_total) and (z.p_input==z.p_work).all()
    print(z.groupby(['series','arm'])[['p_equal','p_tokens','p_span','p_solo','p_work','d_active','d_whole','d_steps','d_alone','d_alone_n','client_tail']].sum().round(2).to_string(),flush=True)
    print(pd.DataFrame(curves).query('condition=="solo"').round(3).to_string(index=False))
    write(t,out,'service_jobs');write(curves,out,'service_gaps')
if __name__=='__main__':main()