"""Causal message boundaries, independent local durations, no cross-host offset.
Re-open each archived scheduler, rank and client stream. P's observed wait
window has to fall inside the client request/reply, leaving a guaranteed
overlap with the D queue of other sessions. Assume accurate local durations.
"""
from collections import defaultdict,Counter
from pathlib import Path
import sys
import pandas as pd,numpy as np
from audit import rows,events,write,de_rid,PAGE
from warm_room import data,collect,greedy,lp,clock,NS,CAP,recent
def reconstruct(base,series,arm):
    path=(base if series=='pilot' else base/'diagnosis')/arm
    c=list(rows(path/'client.jsonl.gz'))
    t0,=[r['window_start'] for r in c if 'window_start' in r]
    good={r['id']:r for r in c if r.get('start',-1)>=t0 and r['state']=='done'}
    pmap={r['p_id']:i for i,r in good.items()}
    dmap={r['d_id']:i for i,r in good.items()}
    assert len(pmap)==len(good)==len(dmap)
    wait=defaultdict(list);pos=defaultdict(list);last=defaultdict(list)
    queues=defaultdict(dict)
    for e in events(path):
        kind=e['event']
        if e['instance']=='P0':
            if kind=='schedule':
                for h in e['waiting']:
                    i=pmap.get(de_rid(h))
                    if i:wait[i].append(e['ts_ns'])
                for h,n in e['scheduled'].items():
                    i=pmap.get(de_rid(h))
                    if i:
                        assert n>0;pos[i].append(e['ts_ns'])
            if kind=='sample_step':
                for h in e['batch']:
                    i=pmap.get(de_rid(h))
                    if i:last[i].append(e['step_ns'])
        elif kind=='queued':
            i=dmap.get(de_rid(e['request']))
            if not i:continue
            assert good[i]['decode']==e['instance'] and e['hbm_tokens']==0
            assert e['rank'] not in queues[i]
            queues[i][e['rank']]=(e['ts_ns']-t0,sum(e['logical_missing']))
    ref=pd.read_csv(path/'requests.csv').set_index('id')
    result={}
    for i,f in good.items():
        ts=min(pos[i]);te=max(last[i])
        assert ts<te
        # P timeline: earliest scheduler snapshot with waiting[id] ->
        # first positive schedule -> last worker sample for this prefill.
        observed=ts-min([ts]+wait[i])
        assert abs(observed-float(ref.loc[i,'p_wait_observed_ms'])*1e6)<5
        a=f['start']-t0
        slack=f['p_end']-f['start']-(te-ts)-observed
        assert slack>=0
        L=(f['input_tokens']-1+PAGE-1)//PAGE+3
        q=queues[i]
        assert set(q)=={0,1} and q[0][1]==q[1][1]==L
        result[i]=dict(id=i,ss=i.rsplit('-',1)[0],d=f['decode'],start=a,
                     p_end=f['p_end']-t0,post=f['d_submit']-t0,last=f['end']-t0,
                     q2=max(q[0][0],q[1][0]),blocks=L,wait=observed,slack=slack,
                     work=te-ts,first=a+observed,latest=a+observed+slack)
    return result

def main(src,out):
    j,x=data(out);arms={};details=[];summ=[];packs=[];sweep=[]
    for key,g,v in collect(j,x):
        s,a,h=key
        if (s,a) not in arms:arms[s,a]=reconstruct(src,s,a)
        f=arms[s,a]
        jobs=sorted([b for b in f.values() if b['d']==h],key=lambda w:w['q2'])
        assert len(jobs)==len(g)
        for u in g.itertuples():
            b=f[u.id];assert u.submit_ns==b['start'] and u.post_ns==b['post'] and b['q2']>=u.both
        selected=[]
        for z in v[v.adj>0].itertuples():
            b=f[z.id];p=f[z.previous]
            assert b['start']==z.submit and b['last']>z.enqueue and z.prev_finish==p['last']
            assert p['d']==b['d'] and b['ss']==p['ss']
            # Three nested windows. i) from previous finish until first
            # possible P schedule, ii) entirely after client submit,
            # iii) wholly inside the offset-independent part of the P wait.
            r=dict(series=s,arm=a,decode=h,id=z.id,previous=z.previous,adj=z.adj,
                   earliest=b['first'],latest=b['latest'],start=b['start'],post=b['post'],
                   wait_s=b['wait']/NS,slack_s=b['slack']/NS,work_s=b['work']/NS)
            for tag,lo in [('prior',p['last']),('new',b['start']),('certain',b['start']+b['slack'])]:
                inside=[q for q in jobs if q['ss']!=b['ss'] and q['post']>lo and q['q2']<b['first']]
                r[tag+'_demand']=sum(q['blocks'] for q in inside)
                r[tag+'_pages']=sum(q['blocks']-4 for q in inside)
                r[tag+'_n']=len(inside)
                for dur in [100,1000]:
                    r[tag+'_'+str(dur)]=sum(q['blocks'] for q in inside
                         if q['post']>lo+dur*10**6 and q['q2']<b['first']-dur*10**6)
                n=0;q2=None
                for q in inside:
                    n+=q['blocks']
                    if n>=CAP and q2 is None:
                        q2=q['q2']
                        if tag=='prior':
                            assert 0<=q2-z.cross_at<=2*10**8
                            r['last_witness']=q['id']
                if q2 is not None:r[tag+'_lead']=(b['first']-q2)/NS
            details.append(r);selected.append(r)
        v=v.copy()
        wall=v.id.map({i:b['first'] for i,b in f.items()})
        v['post']=wall
        for tag in ['recorded','pages','late','growing']:
            args=clock(g,v,'post',tag)
            keep,peak,_=greedy(args);total=sum(keep.values())
            assert total==lp(args)
            packs.append(dict(series=s,arm=a,decode=h,mode=tag,pages=v.adj.sum(),upper=total,peak=peak,
                        online=sum(recent(g,v,'post').values()) if tag=='recorded' else None))
    d=pd.DataFrame(details)
    for (s,a),v in d.groupby(['series','arm']):
        for k in ['prior','new','certain']:
            data0=v[k+'_demand']
            summ.append(dict(series=s,arm=a,test=k,n=len(v),minimum=data0.min(),med=data0.median(),
                        met=(data0>=CAP).sum(),met_lo=(v[k+'_pages']>=CAP).sum(),
                        robust100=(v[k+'_100']>=CAP).sum(),robust1000=(v[k+'_1000']>=CAP).sum(),
                        med_wait=v.wait_s.median(),med_extra=v.slack_s.median(),
                        med_left=v[k+'_lead'].median(),min_lead=v[k+'_lead'].min()))
            for cap in [96,128,160,172,192,224,256,288,320,344,384,448,512]:
                sweep.append(dict(series=s,arm=a,test=k,n=len(v),cap=cap,met=(data0>=cap).sum()))
    write(d,out,'warm_bracket');write(summ,out,'warm_bracket_total')
    write(packs,out,'warm_bracket_limits');write(sweep,out,'warm_bracket_sweep')
    print(pd.DataFrame(summ).round(3).to_string(index=False))
    print(pd.DataFrame(packs).query('mode=="recorded"').groupby(['series','arm'])[['pages','upper','online']].sum())
if __name__=='__main__':main(Path(sys.argv[1]),Path(sys.argv[2]))
