"""What would actually need to be sent later if one handoff were skipped?
One change at a time and joint root-to-leaf paths are reported separately.
No free compute and no ex post decision is treated as an online policy.
"""
from placement import *
from audit import STATE

def one_off(seq):
    ans=[]
    for style in ['page','slice']:
        cfg=Conf(transfer=style)
        for g in seq.values():
            full=[0];jobs=[]
            for rk,t in enumerate(g):
                u=t.row
                a,b=t.hit(full,cfg)
                cur=transfer(u.W,a,b,style,style!='page')
                full.append(t.k)
                jobs.append(cur)
            # Consider one temporarily suppressed D update, keeping every other PD send.
            for rk,t in enumerate(g):
                u=t.row
                cost=work=n=immediate=0;first=None
                prev=list(range(rk+1))
                for z in range(rk+1,len(g)):
                    f=g[z];p=f.row
                    a,b=f.hit(prev,cfg)
                    delta=transfer(p.W,a,b,style,style!='page')-jobs[z]
                    lost=p.W-b-p.exact
                    assert delta>=0 and lost>=0
                    if z==rk+1:immediate=lost
                    if delta or lost:
                        if first is None:first=z-rk
                        work+=lost;cost+=delta;n+=1
                    prev.append(f.k)
                ans.append(dict(id=u.id,style=style,seen=u.seen,session=u.session,turn=u.turn,
                    stable=u.stable,end=u.end,end17=u.end17,output=u.target_tokens,
                    immediate=jobs[rk],next_repair_B=cost,net_B=jobs[rk]-cost,first=first,
                    future_mentions=n,lost_if_next_local=immediate,lost_if_local_once=work,
                    has_next=rk+1<len(g),next_seen=rk+1<len(g) and g[rk+1].row.seen,
                    exact=u.exact,base=u.base))
    return pd.DataFrame(ans)

def joint(seq,candidates,style):
    cfg=Conf(transfer=style)
    lifted=[]
    for g in seq.values():
        route=['P' if t.row.id in candidates else 'PD' for t in g]
        v=run_session(g,cfg,force=route)
        z=run_session(g,cfg,force=['PD']*len(g))
        for u,m,x in zip(g,v,z):
            name=u.row.id
            lifted.append(dict(id=name,session=m['session'],origin=u.row.seen,end=u.row.end,
                 suppress=name in candidates,po=m['po'],dlag=max(0,m['wd']-x['wd']),new=m['fwd'],original=x['fwd'],
                 delta=x['fwd']-m['fwd']))
    return pd.DataFrame(lifted)

def main():
    out=Path(sys.argv[1]);seq=load(out)
    # Same endpoint availability as the exact policy. All sessions begin with one warm turn.
    q=one_off(seq)
    write(q,out,'one_skip')
    d=pd.read_csv(out/'joined.csv')
    groups=[];checks=[];roll=[]
    for s,series in d.groupby('series'):
        for a,y in series.groupby('arm'):
            for kind in ['prefix','biggest']:
                y=y.sort_values([('p_ratio' if kind=='prefix' else 'wire_B'),'start_s','id'],
                                  ascending=[kind=='prefix',True,True])
                for rate in [.2,.3,1.]:
                    f=y.iloc[:int(len(y)*rate)].copy()
                    for cadence in [20,50]:
                        cover=1+np.floor(f.relay_interval_s*1000/cadence)
                        selected=set(f[f.output<=cover].id)
                        tag=dict(series=s,arm=a,rule=kind,fraction=rate,ms=cadence)
                        for style in ['page','slice']:
                            h=q[(q.id.isin(selected))&(q['style']==style)]
                            assert len(h)==len(selected)
                            groups.append(dict(**tag,style=style,chosen=len(f),ended=len(h),next=h.has_next.sum(),
                                    next_seen=h.next_seen.sum(),future_query=(h.future_mentions>0).sum(),
                                    immediate=h.immediate.sum(),net_B=h.net_B.sum(),extra=h.next_repair_B.sum(),
                                    direct_local_penalty=h.lost_if_next_local.sum(),
                                    output=h.output.sum(),full_budget=np.minimum(f.output,cover).sum()))
                            w=joint(seq,selected,style)
                            rv=w[w.suppress]
                            cv=w[~w.suppress]
                            assert rv.original.sum()==h.immediate.sum() and not rv.new.sum()
                            roll.append(dict(**tag,style=style,chosen=len(f),ended=len(h),charge=rv.po.sum(),
                                     avoid=rv.original.sum(),later=-cv.delta.sum(),net=w.delta.sum(),
                                     returned=(-cv.delta.clip(upper=0)>0).sum(),
                                     # Future local cost for the first PD after each run if that single request
                                     # had to use D's retained state instead.
                                     d_extra=cv.dlag.sum(),d_max=cv.dlag.max(),
                                     all_B=w.original.sum(),arm_B=w[w.id.isin(y.id)].original.sum()))
                            if kind=='prefix' and rate==.3 and cadence==50:
                                checks.extend([dict(**tag,style=style,**u) for u in w[(w.suppress)|(w.delta!=0)|(w.dlag!=0)].to_dict('records')])
    for g,file in [(groups,'handoff_skip_independent'),(roll,'handoff_skip_joint'),(checks,'handoff_skip_examples')]:
        write(g,out,file)
    # A stronger online candidate experiment. No unavailable output length enters placement.
    arr=[]
    for limit in [0,512,2048,8192,32768]:
        for target in ['off','user','cold','anylong','extreme','all']:
            for cap in ([0] if target=='off' else [16,32,64,128,256,512,0]):
                for history in [0,1]:
                    c=Conf(route='short' if limit else 'p',limit=limit,finish=target,cap=cap,hw=history)
                    rec=simulate(seq,c)
                    for name,test in [('all',lambda x:True),('seen',lambda x:x['seen']),
                            ('no_end',lambda x:not x['end']),('no_end17',lambda x:not x['end17'])]:
                        z=[m for m in rec if test(m)]
                        b=summarize(z,c,'P_completion',name)
                        b['attempt']=sum(m['planned']=='P' for m in z)
                        b['revert']=sum(m['replay']>0 for m in z)
                        b['kept']=sum(m['onp'] for m in z)
                        arr.append(b)
    write(arr,out,'completion')

if __name__=='__main__':main()