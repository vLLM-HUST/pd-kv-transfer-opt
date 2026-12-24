"""Assess P local-restore exposure. Requires the diagnostic arm traces and prior local tables.
Do not add rank times or assign worker calls to requests using byte proportions.
"""
import sys
from pathlib import Path
from collections import defaultdict, Counter
import numpy as np
import pandas as pd
from audit import events, rows, de_rid, NS, ATT, STATE, PAGE, write

def step_log(folder,arm,plan,obs):
    client=list(rows(folder/'client.jsonl.gz'))
    origin,=[r['window_start'] for r in client if 'window_start' in r]
    active={e['p_id']:e['id'] for e in client if origin<=e.get('start',0)<origin+300*NS and 'p_id' in e}
    def who(r):return active.get(de_rid(r))
    steps=[];loader=[[],[]];sched=[];cache=defaultdict(list);snap=[[],[]]
    for e in events(folder):
        if e['instance']!='P0':continue
        typ=e['event'];t=e['ts_ns']
        if typ=='lookup':cache[e['request']].append((t,'lookup',e['hbm']))
        if typ=='dram':cache[e['request']].append((t,'dram',e['additional']))
        if typ=='schedule':sched.append((t,e['scheduled']))
        if typ=='sample_step':steps.append((e['begin'],e['step_ns'],t,e['batch']))
        if typ=='store_load':loader[e['rank']].append((e['begin'],t))
        if typ=='sent':snap[e['rank']].append((e['d2h_start'],e['d2h_end']))
    sched.sort();steps.sort()
    assert [s[-1] for s in steps]==[r[1] for r in sched]
    for c in cache.values():c.sort()
    a,b=[np.array(sorted(q),dtype=np.int64) for q in loader]
    assert len(a)==len(b)
    for r in (a,b):assert (r[:,1]>=r[:,0]).all() and (r[1:,0]>=r[:-1,1]).all()
    durA,durB=a[:,1]-a[:,0],b[:,1]-b[:,0]
    # Number each worker call independently in timestamp order. Long calls should coincide by ordinal.
    gt=lambda t:np.flatnonzero(t>1_000_000)
    same=np.array_equal(gt(durA),gt(durB))
    seen=set();tab=[]
    def at_start(z,i,rank):
        return sum(1 for l,h in snap[rank] if l<z[i,0]<=h)
    def overlaps(z,i):
        st,en=z[i]
        m=0
        for l,h in sorted(snap[0 if z is a else 1]):
            if l>=en:break
            if h>st:
                n=max(st,l)
                m+=max(0,min(h,en)-n)
                st=max(h,st)
        return m/NS
    for (s,work),(begin,end,log,batch) in zip(sched,steps):
        if begin<origin:continue
        assert s<=begin<=end<=log
        j=np.searchsorted(a[:,0],begin)
        assert j+1<len(a) and a[j,1]<=end<a[j+1,0]
        allids=[who(k) for k in batch]
        assert all(allids) and len(allids)==len(set(allids))
        first=[];hits=[]
        for rid,cost in batch.items():
            name=who(rid)
            if name in seen:continue
            seen.add(name);first.append(name)
            avail=[t for t in cache[rid] if t[0]<=s]
            assert avail and avail[-1][-1]%PAGE==0
            assert next(t[-1] for t in reversed(avail) if t[1]=='lookup')==0
            hit=avail[-1][-1]
            if name in obs.index:assert hit==obs.loc[name,'p_hit']
            hits.append(int(hit))
        item=dict(arm=arm,step=len(tab),at=(begin-origin)/NS,rank_call=int(j),n=len(batch),batch='|'.join(allids),n_first=len(first),
                  admitted='|'.join(first),hit=sum(hits),positives=sum(h>0 for h in hits),work=sum(batch.values()),
                  runner=(end-begin)/NS,logdelay=(log-end)/NS,rank0=durA[j]/NS,rank1=durB[j]/NS,
                  a_start=(a[j,0]-begin)/NS,b_start=(b[j,0]-begin)/NS,
                  after0=(end-a[j,1])/NS,after1=(end-b[j,1])/NS,
                  stage0=overlaps(a,j),stage1=overlaps(b,j),stageBefore0=at_start(a,j,0),stageBefore1=at_start(b,j,1),
                  otherBefore0=at_start(a,j,1),otherBefore1=at_start(b,j,0),cross_rank_overlapping=(max(a[j,0],b[j,0])<=min(a[j,1],b[j,1])))
        assert bool(item['hit'])==bool(durA[j]>1_000_000)==bool(durB[j]>1_000_000)
        for k in [512,2048]:
            choose=[i for i in first if plan.loc[i,'exact']<=k and i in obs.index]
            def selected(i): return i in obs.index and plan.loc[i,'exact']<=k
            item.update({f'short{k}':len(choose),f'hit{k}':sum(h for i,h in zip(first,hits) if i in choose),
                         f'all{k}':int(all(map(selected,allids))),
                         f'any{k}':int(any(map(selected,allids))),f'solo{k}':int(len(allids)==1 and all(map(selected,allids)))})
        tab.append(item)
    x=pd.DataFrame(tab)
    detail=[]
    for keys,flag in [('all',x.hit>=0),('with_load',x.hit>0),('without_load',x.hit==0),('one_positive',(x.n==1)&(x.hit>0)),
                      ('both_without_stage',(x.hit>0)&(x.stage0==0)&(x.stage1==0)),
                      ('rank1_stage',(x.hit>0)&(x.stage1>0))]:
        y=x[flag]
        if y.empty:continue
        w=dict(arm=arm,section=keys,steps=len(y),requests=int(y.n_first.sum()),compute=int(y.work.sum()),hits=int(y.hit.sum()),
               reader_calls=len(a),long_agree=same,after1_negative=(y.after1<0).sum(),adjacent_outside=(y.b_start>y.runner).sum(),
               later=(y.rank1>y.rank0).sum(),overlap=y.cross_rank_overlapping.sum())
        for col in ['rank0','rank1','runner','logdelay','stage0','stage1']:
            ww=y[col];w.update({col+'_sum':ww.sum(),col+'_median':ww.median(),col+'_p90':ww.quantile(.9)})
            if y.hit.nunique()>1 and ww.nunique()>1:w[col+'_rho']=y.hit.corr(ww,method='spearman')
        detail.append(w)
    masks=[]
    for k in [512,2048]:
        for tag in ['solo','all','any']:
            flagged=(x[tag+str(k)]==1)
            for subt,f in [('steps',flagged),('loads',flagged&(x.hit>0))]:
                z=x[f]
                masks.append(dict(arm=arm,k=k,selection=tag,scope=subt,n=len(z),current=int(z.work.sum()),first=int(z.n_first.sum()),
                     tokens_hit=int(z.hit.sum()),actual_short_hit=int(z['hit'+str(k)].sum()),
                     rank0=z.rank0.sum(),rank1=z.rank1.sum(),runner=z.runner.sum(),all_runner=x.runner.sum(),
                     rank0_base=x.rank0.sum(),rank1_base=x.rank1.sum(),rank0_share=z.rank0.sum()/x.rank0.sum(),
                     rank1_share=z.rank1.sum()/x.rank1.sum(),runner_share=z.runner.sum()/x.runner.sum()))
    assert set(obs.index)<=seen
    for idx in (0,1):
        for name in ['stageBefore','otherBefore']:
            for active in (False,True):
                y=x[(x.hit>0)&((x[name+str(idx)]>0)==active)]
                if len(y):detail.append(dict(arm=arm,section=name+str(idx)+'_'+str(active),steps=len(y),hits=int(y.hit.sum()),
                       rank0_median=y.rank0.median(),rank1_median=y.rank1.median(),
                       runner_median=y.runner.median(),midHit=y.hit.median()))
    return tab,detail,masks

def main():
    base,out=map(Path,sys.argv[1:3])
    x=pd.read_csv(out/'joined.csv')
    plan=pd.read_csv(out/'plan.csv').set_index('id')
    assert plan.index.is_unique
    data=x.merge(plan[['exact','base','ideal']],how='left',left_on='id',right_index=True,validate='m:1')
    r=pd.read_csv(out/'rank_events.csv')
    raw=[]
    for (series,arm),a in data.groupby(['series','arm'],sort=False):
        assert (a.d_hits_r0==a.d_hits_r1).all()
        for k in (0,512,2048,8192):
            for source in (['all'] if k==0 else ['base','exact']):
                y=a if not k else a[a[source]<=k]
                row=dict(series=series,arm=arm,threshold=k,scope=source,n=len(y),out=int(y.output.sum()),p_compute=int(y.p_work.sum()),
                     p_att_B=int(y.p_hit.sum()//PAGE*2*ATT),p_if_state_B=int((y.p_hit>0).sum()*STATE),
                     d_att_B=int(ATT*(y.d_hits_r0+y.d_hits_r1).sum()),forward=int(y.wire_B.sum()),
                     repeat=int((y.p_first_work!=y.p_work).sum()),calls=int((y.p_hit>0).sum()))
                for rank in [0,1]:
                    g=r[(r.series==series)&(r.arm==arm)&(r['rank']==rank)&(r.id.isin(y.id))]
                    assert len(g)==len(y) and g.id.is_unique
                    row['dst_calls_s'+str(rank)]=g.restore.sum()
                    row['dst_write_s'+str(rank)]=g.finish.sum()
                raw.append(row)
    logs=[];detail=[];z=[]
    for arm in 'AB':
        v=data[(data.series=='diag')&(data.arm==arm)].set_index('id')
        assert v.index.is_unique
        a,b,c=step_log(base/'diagnosis'/arm,arm,plan,v)
        logs+=a;detail+=b;z+=c
    write(raw,out,'local_demand');write(logs,out,'local_steps');write(detail,out,'local_checks');write(z,out,'local_masks')
    print(pd.DataFrame(raw).query("scope in ['all','exact']")[['series','arm','threshold','n','p_compute','p_att_B','d_att_B','forward','dst_calls_s0','dst_calls_s1']].round(2).to_string(index=False))
    print(pd.DataFrame(detail)[['arm','section','steps','after1_negative','rank0_sum','rank1_sum','rank0_rho','rank1_rho','runner_rho']].round(4).to_string(index=False))
    print(pd.DataFrame(z).query('scope=="steps"')[['arm','k','selection','n','rank0_share','rank1_share','runner_share']].round(4).to_string(index=False))
if __name__=='__main__':main()