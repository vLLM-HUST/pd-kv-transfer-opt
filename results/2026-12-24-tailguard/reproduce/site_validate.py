"""An independent resource and timeline audit of the frozen-service construction.
python -B site_validate.py OUT
"""
from site_screen import *
from eight_history import build
def pages(g,full,lookup):
    z=[];seeds=0;fresh=0;outpages=0;active=0;history=0
    for key,q in g.groupby('session'):
        q=q.sort_values('turn')
        k=q.turn.iat[0]-1
        w=full[key];c=lookup[key]
        prev=w[k]//PAGE;seeds+=prev
        history+=1
        assert list(q.turn)==list(range(k+1,k+1+len(q)))
        for p in q.itertuples():
            h=int((np.minimum(w[k:p.turn],c[p.turn,k:p.turn]).max()))
            h=min(h,p.W)//PAGE
            assert h==(p.W-p.planned)//PAGE and p.W==w[p.turn]
            assert p.p_hit<=h*PAGE and p.d_hits_r0<=h
            fresh+=int(p.W//PAGE-h)
            outpages+=int((p.W+p.output)//PAGE-p.W//PAGE)
            active+=1
    # Legal full-page input checkpoints on each executor. If each aligned page
    # also kept recurrent+conv, and every D-created extra complete page were unique:
    both=(2*(seeds+fresh)+outpages)*(STATE+2*ATT)
    extra=(2*(seeds+fresh+history+active)+outpages)*(STATE+2*ATT)
    return dict(warm_pages=seeds,new_pages=fresh,possible_extra_generated_pages=outpages,
            dual_checkpoints_B=both,extra_endpoints_B=extra)
def independently(v,tag='measured',cap=172):
    # No reliance on the queue implementation in site_screen. Rebuild each job's
    # earliest P start by interval intersections with all previous allocations.
    assert v.id.is_unique
    p=v.sort_values('begin').reset_index(drop=True)
    def same(x,y):assert abs(x-y)<4e-6,(x,y)
    for i,u in enumerate(p.itertuples()):
        prev=p.iloc[:i];ready=max(u.available,prev.p_complete.max() if i else 0)
        for h in [ready]+sorted(v0 for v0 in prev.p_release if v0>ready):
            live=prev[prev.p_release>h+1e-8]
            if len(live)<16 and live.blocks.sum()+u.gate<=cap:break
        same(u.begin,h)
        same(u.p_held,live.blocks.sum()+u.blocks)
        a=1 if tag=='measured' else 1.2
        f=.25 if tag=='measured' else .5
        same(u.p_complete-u.begin,u.p_span*a+f)
        same(u.p_release-u.both_ready,.05 if tag=='measured' else 1.2)
        x=[]
        for k in ('0','1'):
            r=prev['lane_end'+k].max() if i else 0
            delay=max(0,u.p_complete-u.p_end)
            e=getattr(u,'enqueue'+k)+delay
            gap=getattr(u,'get'+k)-max(getattr(u,'enqueue'+k),prev['ready'+k].max() if i else 0)
            launch=max(e,r)+gap
            same(getattr(u,'queue'+k),e);same(getattr(u,'launch'+k),launch)
            delta=getattr(u,'ready'+k)-getattr(u,'get'+k)
            if tag=='faster':delta=delta-getattr(u,'tcp'+k)+getattr(u,'wire_B'+k)/(5e8)
            x.append(launch+delta)
            same(getattr(u,'lane_end'+k),x[-1])
        same(u.both_ready,max(x));same(u.late,u.both_ready-u.ready)
    if v.late.max()<=1e-6:
        for u in v.itertuples():
            assert u.both_ready<=u.ready+1e-6<=u.first_step+1e-6
            a=min(u.queue0,u.queue1)
            live=v[(v[['queue0','queue1']].min(axis=1)<=a)&(v.client_end>a)]
            assert live.d_full.sum()+3<=CAP and len(live)<=SLOTS
            last=v[(v.session==u.session)&(v.turn<u.turn)]
            if len(last):
                t=last.sort_values('turn').iloc[-1]
                assert u.submit_model>=t.finish_model+u.tool_gap_s-1e-6
                assert t.finish_model<=u.begin+1e-6
def main(folder):
    z,items=read(folder)
    v=pd.read_csv(folder/'site_proof.csv')
    raw=pd.read_csv(folder/'views.csv').rename(columns={'original_lcp':'prefix_tokens'})
    raw['prompt_tokens']=raw.actual
    l={s:build(g) for s,g in raw.groupby('session')};w={s:g.actual.values-1 for s,g in raw.groupby('session')}
    checks=[];costs=[];evidence=[]
    for (ss,a,home),t in v.groupby(['series','arm','home']):
        key=dict(series=ss,arm=a,home=home)
        independently(t)
        info=pages(t,w,l)
        q=z[(z.series==ss)&(z.arm==a)&(z.home==home)]
        x=Pipe(add_link(q,items[(items.series==ss)&(items.arm==a)&(items.decode==home)],home=='D1'))
        spec=dict(off=.5,ack=1.2,factor=1.2,mode='rate',gbps=1.)
        f,d=x.run(detail=True,**spec);independently(d,'faster')
        evidence.append(d)
        print(ss,a,home,'fixed window stress',f,info,flush=True)
        n=next((i for i in range(int(q.gate.max()),173) if x.run(cap=i,**spec)['feasible']),None)
        if n:
            z1,t1=x.run(cap=n,detail=True,**spec);independently(t1,'faster',n)
            assert n==q.gate.max() or not x.run(cap=n-1,**spec)['feasible']
        ri=x.limit('gbps',lo=.001,hi=30,increasing=False,**{k:v for k,v in spec.items() if k!='gbps'})
        checks.append(dict(**key,**f,**info,stress_min_P=n,threshold_rate=ri,
            actual_end=q.client_end.max(),modeled_end=d.finish_model.max() if f['feasible'] else np.nan,
            held_D5=peak(q.enqueue-.005,q.end+.005,q.d_full),
            held_D10=peak(q.enqueue-.01,q.end+.01,q.d_full)))
        for setup in (.0,.25,.5):
            for mode in ('lane','rate'):
                for order in ('enqueue','available','p_end'):
                    for pace in (0.,.5,1.):
                        if mode=='rate' and pace:continue
                        u=Pipe(x.g,order)
                        r=u.run(mode=mode,off=setup,tcp=pace,ack=.05)
                        costs.append(dict(**key,mode=mode,off=setup,cut=pace,order=order,**r))
    write(checks,folder,'site_verified')
    write(pd.concat(evidence),folder,'site_stress')
    write(costs,folder,'site_order')
if __name__=='__main__':main(Path(sys.argv[1]))