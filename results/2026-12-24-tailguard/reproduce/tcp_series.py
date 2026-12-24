"""Reanalyse public E7/E8/E9 timed records. Reading only the .npz files made by public_tcp.py.
No assumption that a paper's TTFT/TPOT goal equals a maximum stream-gap limit.
"""
from pathlib import Path
import sys,itertools,math
import numpy as np
import pandas as pd
from audit import write

def read(src,k):
    with np.load(src/'clean'/(k+'.npz')) as data:return dict(data)

def a_stream(times,b):
    # Necessary and sufficient for fixed first delivery, per-event delay <= d
    # and every delivered gap <= b. Times in ms, same stream.
    x=times-np.arange(len(times))*b
    return x.max()-x[0], (x-np.minimum.accumulate(x)).max()

def play(times,b,d):
    # Explicitly causal; send first immediately. No clipping at the last arrival.
    # A late input is emitted as soon as available, but still counts as a violation.
    used=[times[0]]
    for a in times[1:]:used.append(max(a,min(a+d,used[-1]+b)))
    return np.array(used)

def validate():
    for n in range(1,5):
        for v in itertools.product(range(5),repeat=n):
            r=np.cumsum([0,*v])
            for h in [1,2,3]:
                p,q=a_stream(r,h)
                for d in [0,1,2,4]:
                    s=play(r,h,d)
                    check=max(np.diff(s))<=h
                    assert s[0]==0 and np.all((s>=r)&(s<=r+d)) and min(np.diff(s))>=0
                    assert check==bool(p==0 and q<=d)
                    # Independent exact feasibility with integer times.
                    options={0}
                    for t in r[1:]:
                        options=set(u for u in range(t,t+d+1) if any(j<=u<=j+h for j in options))
                    assert bool(options)==check
    return True

def collect(v):
    out=v['outlen'];t=v['ttft']
    gaps=[v['gaps'][a:b] for a,b in zip(v['indptr'][:-1],v['indptr'][1:])]
    q=pd.DataFrame(dict(pos=np.arange(len(out)),a=v['start'],input=v['inlen'],out=out,ttft=t,end=v['e2e'],ok=v['ok'],
          tpot=(v['e2e']-t)/np.maximum(1,out-1),h=[g.max(initial=0) for g in gaps],events=[len(g)+1 for g in gaps]))
    q['aligned']=q.events==q.out
    for b in [30,50]:
        q[f'cnt{b}']=[int((g>b).sum()) for g in gaps]
        first=[];delta=[]
        for g in gaps:
            f,m=a_stream(np.r_[0.,g.cumsum()],b)
            first.append(f);delta.append(m)
        q[f'warm{b}']=first;q[f'need{b}']=delta
    return q,gaps

def row_metrics(q,key):
    valid=q[q.ok];t=valid.ttft<=1000
    tt=dict(tag=key,ok_n=len(valid),max_active=int((np.searchsorted(np.sort(valid.a),np.sort(valid.a),side='right')-
        np.searchsorted(np.sort(valid.a+valid.end),np.sort(valid.a),side='right')).max(initial=0)),late1=int((~t).sum()))
    for k in ['ttft','end','h','tpot']:
        y=valid[k] if k!='tpot' else valid[k][valid.out>=2]
        tt[k+'_mean']=y.mean()
        for p in [50,90,95,99]:tt[k+str(p)]=y.quantile(p/100)
    for b in [30,50]:
        raw=(valid.h<=b)&t
        tt[f'max{b}']=raw.sum();tt[f'gap{b}']=(valid.h<=b).sum()
        tt[f'avg{b}']=((valid.tpot<=b)&t).sum()
        tt[f'cnt{b}']=int(valid[f'cnt{b}'].sum())
        tt[f'gap{b}_fraction']=float(raw.sum())/len(q)
        tt[f'violated{b}_despite_avg']=int(((valid.tpot<=b)&(valid.h>b)).sum())
        for d in [0,5,10,15,20,25,30,40,50,100,200,500]:
            hit=t&(valid[f'warm{b}']<=1e-8)&(valid[f'need{b}']<=d+1e-8)
            tt[f'play{b}_{d}']=hit.sum()
            if d==0:assert np.array_equal(hit,raw)
        tt[f'play{b}_inf']=(t&(valid[f'warm{b}']<=1e-8)).sum()
        tt[f'firstblock{b}']=(valid[f'warm{b}']>1e-8).sum()
        tt[f'need{b}p90']=valid[f'need{b}'].quantile(.9)
    return tt

def actual_play(v,q,gaps,b,d):
    extra=np.zeros(len(q));violate=np.zeros(len(q),dtype=bool)
    maxhold=0;count=0
    for row in q[q.ok].itertuples():
        i=row.pos;x=np.r_[0,gaps[i].cumsum()]
        y=play(x,b,d);deltas=y-x
        assert deltas.min()>=-1e-6 and deltas.max()<=d+1e-6 and np.min(np.diff(y),initial=0)>=-1e-6
        ok=(np.diff(y).max(initial=0)<=b+1e-7)
        assert ok==bool(getattr(row,f'warm{b}')<=1e-8 and getattr(row,f'need{b}')<=d+1e-8)
        violate[i]=not ok;extra[i]=y[-1]-x[-1]
        maxhold=max(maxhold,deltas.max());count+=int((deltas>1e-8).sum())
    baseline=(q.a+q.end)[q.ok].max()
    relaxed=(q.a+q.end+extra)[q.ok].max()
    return dict(limit=b,hold=d,n_ok=((~violate)&q.ok).sum(),
          ontime=((~violate)&q.ok&(q.ttft<=1000)).sum(),n_held=count,worst_delay=maxhold,
          mean_extra_last=extra[q.ok].mean(),last90=np.quantile(extra[q.ok],.9),
          whole_delta=relaxed-baseline,elapsed=baseline/1000)

def burst(q,gaps,b,n):
    # Proxy is round-robin. Client chronological order is only a consistency check.
    # No actual routing is observed. The any-replica overlap does not need that assumption.
    t=q.a.to_numpy();ft=t+q.ttft.to_numpy();L=q.input.to_numpy()
    rr=np.argsort(np.argsort(t))
    summary=[];items=[]
    stalls=[]
    for r in q.itertuples():
        if not r.ok:continue
        g=gaps[r.pos];end=np.cumsum(g)+ft[r.pos]
        for j in np.flatnonzero(g>b):
            stalls.append((r.pos,j,end[j]-g[j],end[j],g[j]))
    if not stalls:return [],[]
    S=np.array(stalls)
    victims=S[:,0].astype(int);mid=(S[:,2]+S[:,3])/2
    for shift in [-500,-250,-200,-100,-50,0,50,100,200,250,500]:
        curr=mid+shift
        active=(t[None,:]<=curr[:,None])&(ft[None,:]>=curr[:,None])&(np.arange(len(t))[None,:]!=victims[:,None])
        same=active&((rr[victims,None]-rr[None,:])%n==0)
        maxL=np.max(active*L[None,:],axis=1)
        samL=np.max(same*L[None,:],axis=1)
        for limit in [512,1024,1536,2048,2560,3700]:
            hit=maxL>=limit;local=samL>=limit
            summary.append(dict(gap=b,threshold=limit,offset=shift,n=len(stalls),all_victims=len(set(victims)),
                possible_peers=(L>=limit).sum(),long_victims=(L[np.unique(victims)]>=limit).sum(),
                hit=hit.sum(),hit_requests=len(set(victims[hit])),consistent=local.sum(),
                peer_ids=len(np.flatnonzero(active.any(axis=0)&(L>=limit)))))
        if shift==0:
            ix=same.argmax(axis=1);ix[same.sum(axis=1)!=1]=-1
            for k,(i,j,a,e,g) in enumerate(stalls):
                items.append(dict(victim=i,input=L[i],gap_index=j,t0=a,t1=e,gap=g,max_active=maxL[k],
                    rr_max=samL[k],rr_single=ix[k],peers=active[k].sum(),rr_peers=same[k].sum()))
    return summary,items

def pairview(xs,meta,out):
    z=pd.concat(xs,ignore_index=True);write(z,out,'tcp_azure_requests')
    g=z.groupby(['config','pos'],sort=True)[['a','ttft','end','h','tpot','input','out']].median()
    one=[];comparisons=[]
    for base,test in [('26_B3','26_1P2D'),('26_B3','26_2P1D'),('26_B2','26_1P1D'),('31_B2','31_1P1D')]:
        a=g.loc[base];b=g.loc[test]
        assert len(a)==600 and a[['input','out']].equals(b[['input','out']])
        pair=pd.DataFrame({'ref':base,'test':test,'pos':a.index,'input':a.input,'out':a.out})
        for col in ['a','ttft','end','tpot','h']:
            pair[col+'_base']=a[col];pair[col+'_new']=b[col];pair[col+'_delta']=b[col]-a[col]
        one.append(pair)
        for tag,sel in [('all',a['out']>0),('old_gap_gt30',a.h>30),('old_gap_le30',a.h<=30),('old_gap_gt50',a.h>50),
                ('long_prompt',a.input>=2048),('short_prompt',a.input<2048),('old_gap_gt30_short', (a.h>30)&(a.input<2048))]:
            x=pair.loc[sel]
            if len(x)==0:continue
            entry=dict(ref=base,test=test,group=tag,n=len(x),
                       offset_max=x.a_delta.abs().max(),both_improve=((x.h_delta<0)&(x.end_delta<0)).sum(),
                       gap_only=((x.h_delta<0)&(x.end_delta>0)).sum())
            for col in ['ttft','end','tpot','h']:
                entry.update({col+'_improve':int((x[col+'_delta']<0).sum()),col+'_base':x[col+'_base'].mean(),
                        col+'_test':x[col+'_new'].mean(),col+'_diff':x[col+'_delta'].mean(),col+'_med':x[col+'_delta'].median()})
            comparisons.append(entry)
    write(pd.concat(one,ignore_index=True),out,'tcp_azure_pairs')
    write(comparisons,out,'tcp_pair_stats')
    return pd.DataFrame(comparisons)


def main(src,out):
    assert validate()
    z=pd.read_csv(out/'tcp_raw_runs.csv')
    results=[];azure=[];plays=[];co=[];events=[]
    az=z[z.workload=='azure_conv']
    assert len(az)==21 and az.groupby('config').size().eq(3).all() and az.ok.eq(600).all()
    assert az.input_sha256.nunique()==az.output_sha256.nunique()==1 and az.events_ne_outputs.eq(0).all()
    for r in z.itertuples():
        v=read(src,r.run)
        q,g=collect(v)
        info=dict(run=r.run,stage=r.stage,config=r.config,workload=r.workload,rate=r.rate,
            n=r.n,out=r.out,duration=r.duration,tps=r.tps,errors=r.errors)
        results.append(dict(**info,**row_metrics(q,r.run)))
        if r.workload=='azure_conv':
            y=q.copy();y['config']=r.config;y['run']=r.run
            azure.append(y)
            for b in [30,50]:
                for delay in [5,20,30,50]:
                    plays.append(dict(**info,**actual_play(v,q,g,b,delay)))
            if r.config in ['26_B3','26_B2','31_B2']:
                u,t=burst(q,g,30 if r.config.startswith('26') else 50,3 if r.config=='26_B3' else 2)
                co.extend(dict(run=r.run,config=r.config,**d) for d in u)
                events.extend(dict(run=r.run,config=r.config,**d) for d in t)
        if r.workload=='random' and r.config in ['26_1P1D_aio','26_B2_c1024','26_B2_c512'] and float(r.rate)==8:
            for b,delay in [(30,5),(30,30),(50,30)]:plays.append(dict(**info,**actual_play(v,q,g,b,delay)))
    for name,table in [('quality',results),('play',plays),('overlap',co),('events',events)]:write(table,out,'tcp_'+name)
    res=pairview(azure,z,out)
    print(res.query("group=='all'")[['ref','test','ttft_improve','end_improve','h_improve','gap_only','tpot_improve']].to_string(index=False))
    a=pd.DataFrame(results).query("workload=='azure_conv'")
    print(a.groupby('config').agg(requests=('n','sum'),out=('out','sum'),time=('duration','sum'),tps=('tps','mean'),
        ttft=('ttft90','median'),tpot=('tpot90','median'),gap=('h90','median'),ok=('max30','min')).round(3))
if __name__=='__main__':main(*map(Path,sys.argv[1:3]))