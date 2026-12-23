"""Where real decode work ran out. Population clocks and per-request accounting, no speedup inference.
python -B generation_gaps.py OUT     (requires inflight.py results)
"""
from pathlib import Path
import itertools,sys
import numpy as np,pandas as pd
from audit import write,NS
K=['series','arm','decode'];ID=K+['id']
def data(out):
    j,r,t=(pd.read_csv(out/p) for p in ('inflight_jobs.csv','inflight_ranks.csv','inflight_items.csv.gz'))
    z=j.copy()
    for k in (0,1):
        v=r[r['rank']==k][ID+['first_ns','received_ns','get_ns','ready_ns']]
        z=z.merge(v.rename(columns={s:s[:-3]+str(k) for s in v if s not in ID}),on=ID,validate='1:1')
    z['both_get']=np.maximum(z.get0,z.get1)
    z['both_header']=np.maximum(z.first0,z.first1)
    z['both_land']=np.maximum(z.received0,z.received1)
    z['pages']=(z.wire_B-64389120)//41943040
    assert np.all(z.ready_ns==np.maximum(z.ready0,z.ready1))
    assert np.all(z.received_ns==np.minimum(z.received0,z.received1))
    assert (z.groupby(ID).size()==1).all()
    z['common']=z.groupby(['series','id']).arm.transform('size')==2
    return z,r,t
MILESTONES=['submit_ns','post_ns','queued_ns','both_get','both_header','both_land','ready_ns','first_item_ns']
PHASES=['submit','upstream','admit','both_get','both_header','payload','write','join']
def sequence(g,st):
    v=g.sort_values('first_step').reset_index(drop=True).copy()
    assert np.all(v.last_step-v.first_step+1==v.out)
    assert np.all(np.diff(v.first_step)>0)
    assert np.all(np.diff(v[MILESTONES].to_numpy(),axis=1)>=0)
    for k in MILESTONES[2:]:
        assert np.all(np.diff(v[k])>=0)
    xx=st.drop_duplicates('step').sort_values('step')
    pts=xx.sample_ns.to_numpy()
    assert (np.arange(len(pts))==xx.step).all() and np.min(np.diff(pts))>0
    assert (pts[v.first_step]==v.first_item_ns).all() and (pts[v.last_step]==v.last_item_ns).all()
    prev=-1;owner=None;last=None;rec=[]
    for row in v.itertuples():
        end=pts[prev] if prev>=0 else 0
        k=np.searchsorted(pts,row.both_land,side='right')-1
        # If a previous job has a sample after the last byte arrived, at least
        # one of those jobs had already emitted an item by receipt in this trace.
        before=v[(v.first_step<row.first_step)&(v.last_step>k)]
        live=before[before.first_step<=k]
        rem=max(0,prev-k)
        assert rem==(int(live.last_step.max())-k if len(live) else 0)
        assert len(before)==len(live)
        when=np.searchsorted(pts,row.ready_ns,side='right')-1
        assert 0<=when-k<=rem
        extra=min(row.out,max(0,prev-row.first_step+1))
        step=next((k for k,b in zip(PHASES,MILESTONES) if getattr(row,b)>end),'overlap')
        assert (extra>0)==(step=='overlap')
        rec.append(dict(older_id=owner,last_arrival=last,prev_ns=end,older_step=prev,stage=step,
           extra=extra,at_land=len(live),remain=rem,during_write=when-k,
           submit_to_queued_ms=(row.queued_ns-row.submit_ns)/1e6,
           write_ms=(row.ready_ns-row.both_land)/1e6,
           post_old_ms=(row.ready_ns-end)/1e6,
           no_overlap=extra==0,prior_finished=end<row.ready_ns))
        last=row.id
        if row.last_step>prev:prev=row.last_step;owner=row.id
    v=pd.concat([v,pd.DataFrame(rec)],axis=1)
    assert v.extra.sum()==len(st)-len(pts)
    assert v.extra.gt(0).sum()==sum((xx.entry==1)&(xx['size']>1))
    return v

def parts(v,lo,hi,st):
    # [max earlier completion, readiness) covers each internal idle gap exactly once.
    def clamp(x):return np.clip(np.array(x),lo,hi)
    def dur(a,b):return np.maximum(0,clamp(b)-clamp(np.maximum(v.prev_ns,a)))
    data=v[ID+['stage','pages','older_id','common']].copy()
    a=0
    for name,deadline in zip(PHASES[:-1],MILESTONES[:-1]):
        data[name]=dur(a,v[deadline])/NS
        a=v[deadline]
    measure=dur(0,v.ready_ns)
    overlap=dur(np.maximum(v.first0,v.first1),np.minimum(v.received0,v.received1))
    exact=dur(v.first0,v.received0)+dur(v.first1,v.received1)-overlap
    assert np.all(exact>=dur(v.both_header,v.both_land)) and np.all(exact<=measure)
    assert np.max(abs(data[PHASES[:-1]].sum(axis=1)-measure/NS))<1e-7
    data['empty']=measure/NS
    data['next_wire']=exact/NS
    data['both_wire']=overlap/NS
    data['no_wire']=(measure-exact)/NS
    data['after_prev_s']=clamp(v.prev_ns)/NS
    data['until_ready_s']=clamp(v.ready_ns)/NS
    end=max(0,hi-max(v.last_item_ns.max(),lo))
    info=dict(tail_s=end/NS,empty_s=(measure.sum()+end)/NS,intervals=(measure>0).sum(),
        next_wire_intervals=(exact>0).sum(),next_wire_s=exact.sum()/NS,both_next_ranks_s=overlap.sum()/NS,
        next_after_headers_s=dur(v.both_header,v.both_land).sum()/NS,
        waiting_s=dur(v.queued_ns,v.ready_ns).sum()/NS,
        total_s=(hi-lo)/NS,output=len(st[(st.sample_ns>=lo)&(st.sample_ns<hi)]))
    for name in PHASES[:-1]:info['phase_'+name]=data[name].sum()
    return info,data

def sweep(g,r,lo,hi):
    # Independent event sweep. Use ALL in-progress jobs and both ranks.
    bounds=[lo,hi];events={}
    def add(name,v,a,b):
        u=v[a].to_numpy();w=v[b].to_numpy()
        assert (u<=w).all()
        bounds.extend(u);bounds.extend(w);events[name]=(np.sort(u),np.sort(w))
    add('active',g,'ready_ns','last_item_ns')
    add('sampled',g,'first_item_ns','last_item_ns')
    add('queued',g,'queued_ns','ready_ns')
    add('wire',r,'first_ns','received_ns')
    add('write',r,'received_ns','ready_ns')
    add('get',r,'get_ns','restored_ns')
    add('prepare',r,'pull_ns','first_ns')
    points=np.unique(bounds);points=points[(points>=lo)&(points<=hi)]
    y={k:np.searchsorted(a,points[:-1],side='right')-np.searchsorted(b,points[:-1],side='right') for k,(a,b) in events.items()}
    def count(cond):return int(np.diff(points)[cond].sum())/NS
    empty=y['active']==0;wf=y['wire']>0;alone=y['active']==1
    assert (y['wire']<=2).all() and not (wf&(y['queued']==0)).any()
    return dict(union_empty=count(empty),union_pending=count(empty&(y['queued']>0)),
        single_s=count(alone),multiple_s=count(y['active']>1),
        single_link_s=count(wf&alone),multiple_link_s=count(wf&(y['active']>1)),any_link_s=count(wf),
        empty_link_s=count(wf&empty),empty_no_link_s=count(~wf&empty),
        sample_empty_s=count(y['sampled']==0),sample_link_s=count((y['sampled']==0)&wf),
        double_link_s=count(empty&(y['wire']==2)),
        no_other_s=count(empty&wf&(y['get']==0)&(y['write']==0)&(y['prepare']==0)))

def share_count(g,s):
    # Count extra outputs in shared steps for the common IDs only. Recompute
    # from scratch without altering the real clock or other participants.
    v=g[g.common].copy()
    h=s[s.id.isin(v.id)].sort_values('step').copy()
    assert v.out.sum()==len(h)
    assert v.first_step.is_monotonic_increasing
    p=-1;owner=None;old=[];last=None
    for x in v.itertuples():
        excess=max(0,min(x.out,p-x.first_step+1))
        old.append((owner,last,excess,p))
        last=x.id
        if x.last_step>p:
            owner=x.id;p=x.last_step
    v[['prior_common','previous_common','excess','prior_index']]=pd.DataFrame(old,index=v.index)
    assert v.excess.sum()==len(h)-h.step.nunique()
    k=h.merge(v[['id','first_step']],on='id',validate='m:1')
    k['bonus']=k.first_step!=k.groupby('step').first_step.transform('min')
    assert (k.groupby('id').bonus.sum().reindex(v.id).to_numpy()==v.excess).all()
    d=k.groupby('step').size()
    head=k[k.first_step==k.step]
    assert len(head)==len(v)
    bins={f'batch{i}':sum(d==i) for i in range(1,7)}
    return v,dict(n=len(v),output=len(h),steps=h.step.nunique(),overlap=(v.excess>0).sum(),excess=v.excess.sum(),**bins)
def leave(t,tag):
    Y=t[t.series==tag].copy()
    Y['session']=Y.id.str.rsplit('-',n=1).str[0]
    keep=set.intersection(*(set(g.id) for _,g in Y.groupby('arm')))
    Y=Y[Y.id.isin(keep)]
    out=[]
    for select in ['none']+sorted(Y.session.unique()):
        info={}
        for k,g in Y.groupby('arm'):
            z=g[g.session!=select]
            info.update({k+'_tokens':len(z),k+'_steps':z.groupby(['decode','step']).ngroups})
        assert info['A_tokens']==info['B_tokens']
        out.append(dict(series=tag,excluded=select,**info,more_steps=info['B_steps']-info['A_steps']))
    return out
def main(out):
    j,r,t=data(out);totals=[];cuts=[];js=[];shares=[];per=[];q=[]
    for name,g in j.groupby(K):
        mask=lambda a:a[(a.series==name[0])&(a.arm==name[1])&(a.decode==name[2])]
        rank=mask(r);s=mask(t)
        v=sequence(g,s);js.append(v)
        h,d=share_count(v,s);per.append(h);shares.append(dict(zip(K,name))|d)
        spans=[('w300',0,300)]
        if name[0]=='pilot':
            spans+=[('full',0,0),('w125',0,125),('w160',0,160),('body',30,125)]
        else:spans+=[('w35',0,35)]
        for label,L,H in spans:
            lo=int(L*NS);hi=int(H*NS) if H else int(j[(j.series==name[0])&(j.arm==name[1])].finish_ns.max())
            info,z=parts(v,lo,hi,s)
            ref=sweep(v,rank,lo,hi)
            assert abs(info['empty_s']-ref['union_empty'])<1e-7
            assert abs(info['waiting_s']-ref['union_pending'])<1e-7
            assert info['next_wire_s']<=ref['empty_link_s']+1e-7
            assert info['both_next_ranks_s']<=ref['double_link_s']+1e-7
            assert np.isclose(ref['union_empty']+ref['multiple_s']+ref['single_s'],info['total_s'])
            totals.append(dict(zip(K,name))|dict(window=label,**info,**ref));cuts.append(z.assign(window=label))
    v=pd.concat(js);c=pd.concat(per);d=pd.DataFrame(totals)
    p=c[c.arm=='A'].merge(c[c.arm=='B'],on=['series','id','decode'],validate='1:1',suffixes=('_A','_B'))
    assert (p.out_A==p.out_B).all() and (p.wire_B_A==p.wire_B_B).all()
    p['change']=p.excess_B-p.excess_A
    p['category']=np.select([(p.excess_A>0)&(p.excess_B>0),p.excess_A>0,p.excess_B>0],
                                  ['both','A_only','B_only'],default='neither')
    p['same_last_end']=(p.older_id_A==p.older_id_B)&p.older_id_A.notna()
    p['same_immediate']=(p.last_arrival_A==p.last_arrival_B)&p.last_arrival_A.notna()
    q=leave(t,'pilot')+leave(t,'diag')
    for k,w in [('clocks',v),('windows',d),('cuts',pd.concat(cuts)),('shares',shares),('pairs',p),('leave',q)]:
        write(w,out,'gap_'+k)
    print(d.groupby(['series','window','arm'])[['empty_s','waiting_s','next_wire_s','empty_link_s','double_link_s','no_other_s','tail_s','single_s','multiple_s','sample_link_s']].sum().round(3).to_string())
    print(p.groupby(['series','category']).agg({'id':'size','excess_A':'sum','excess_B':'sum','change':'sum'}))
    print(pd.DataFrame(q).groupby('series').more_steps.describe())
if __name__=='__main__':main(Path(sys.argv[1]))