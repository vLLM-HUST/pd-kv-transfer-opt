"""How many hot local opportunities can fit before another D stream starts?
The timeline and set of candidates are frozen observations. No proposed route
is replayed on the machines. Uses no raw prompts or output token values.
"""
from pathlib import Path
from itertools import product,permutations
import sys,collections
import pandas as pd,numpy as np
from warm_room import data,K,CAP,ATT,write
from placement import load

def classify(out):
    j,w=data(out)
    h=pd.read_csv(out/'warm_shadow.csv')
    h=h[(h['mode']=='snap')&(h.delay=='0')&(h.adj>0)]
    y=h.merge(w,on=K+['id','adj','previous'],validate='1:1')
    r=pd.read_csv(out/'inflight_ranks.csv')
    jobs={key:x for key,x in j.groupby(K)}
    ranks={key:x for key,x in r.groupby(K)}
    rows=[]
    for z in y.itertuples():
        key=(z.series,z.arm,z.decode)
        b=jobs[key];rr=ranks[key];s=z.submit
        a0=b[(b.ready_ns<=s)&(s<b.last_item_ns)]
        q0=b[(b.queued_ns<=s)&(s<b.ready_ns)]
        p0=b[(b.post_ns<=s)&(s<b.queued_ns)]
        d0=b[(b.last_item_ns<=s)&(s<b.finish_ns)]
        assert z.active==len(a0)+len(q0)+len(d0)
        upcoming=b[b.ready_ns>s].sort_values('ready_ns').iloc[0]
        row=dict(zip(K,key))|dict(id=z.id,prev=z.previous,t=s/1e9,gen=len(a0),pend=len(q0),
            post0=len(p0),tail0=len(d0),next=upcoming.id,hot=z.full,enough=z.enough,
            total_free=CAP-z.busy-z.checkpoints*3,head=z.remaining,age=z.age_s,tool=z.tool_s,
            context=z.blocks,warm=z.adj,new_input=z.new_input,out=b[b.id==z.id].out.item(),
            B=z.wire,end=upcoming.ready_ns/1e9,span=(upcoming.ready_ns-s)/1e9 if not len(a0) else 0,
            live=z.active,restore=((rr.get_ns<=s)&(s<rr.restored_ns)).sum(),
            before=((rr.restored_ns<=s)&(s<rr.first_ns)).sum(),
            recv=((rr.first_ns<=s)&(s<rr.received_ns)).sum(),
            write=((rr.received_ns<=s)&(s<rr.ready_ns)).sum())
        # Hold through actual occupancy of other requests and report the first
        # additional capacity risk. Admission gate at submission is separate.
        timeline={s:0}
        for f in b[b.id!=z.id].itertuples():
            if f.queued_ns>=upcoming.ready_ns or f.finish_ns<=s:continue
            begin=max(s,f.queued_ns)
            timeline[begin]=timeline.get(begin,0)+f.minblocks
            timeline[f.finish_ns]=timeline.get(f.finish_ns,0)-f.minblocks
        room=0;stop=upcoming.ready_ns
        for t,delta in sorted(timeline.items()):
            if t>=stop:break
            room+=delta
            if room+z.blocks>CAP:
                stop=t;break
        row['room_only']=(stop-s)/1e9 if not len(a0) else 0
        rows.append(row)
    return pd.DataFrame(rows),j

def maximum(start,dur,stop):
    # At most one inserted stream at any instant. Enumerate small groups only.
    assert len(start)<=8
    k=0
    def test(t,rest,n):
        nonlocal k
        k=max(k,n)
        if n+len(rest)<=k:return
        for i in rest:
            e=max(t,start[i])+dur[i]
            if e<=stop[i]+1e-8:test(e,[a for a in rest if a!=i],n+1)
    test(0.,list(range(len(start))),0)
    return k
def timing(v):
    # Use a shared time interval if two candidate arrivals point to the same
    # next-ready marker. No claim that a prior release can remain usable
    # while the other executes, nor that the real path is serial.
    for rate,extra,step in [(float('inf'),0,.015),(8000,.1,.020),(8000,.1,.025),(4000,.25,.030)]:
        y=v.copy()
        costs=y.new_input/rate+extra
        dur=costs+(y.out-1)*step
        y['dur']=dur
        for kind in ['span','room_only']:
            y['stop']=y.t+y[kind]
            feasible=(y[kind]>=dur)
            plan=sum(maximum(g.t.values,g.dur.values,g.stop.values) for _,g in y.groupby(['decode','next']))
            one=y.loc[feasible]
            yield dict(kind=kind,rate=0 if rate==float('inf') else rate,extra=extra,step=step,
                   cases=len(y),gaps=y[['decode','next']].drop_duplicates().shape[0],
                   isolated=int(feasible.sum()),serial=plan,input_only=(y[kind]>=costs).sum(),
                   work=int(y.out.sum()),isolated_outputs=int(one.out.sum()),isolated_B=int(one.B.sum()),
                   gap_p10=y[kind].quantile(.1),gap_med=y[kind].median(),gap_p90=y[kind].quantile(.9))
def replay(j,data,ids,long,how):
    # Same ordered inputs as the original individual trajectories, no clock.
    # All nonmoved requests continue through P. D sees the full preceding
    # history. Handoff costs omit the recurrent state when none is required.
    work=orig=extra=moved=steps=wire=skipped=near=0
    for s,g in j.groupby('session'):
        before=[0];allowed=set(g.id)
        turns=data[s]
        assert {v.row.id for v in turns[:len(g)]}==allowed
        for t in (turns if long else turns[:len(g)]):
            r=t.row
            orig+=r.base if how=='grid' else r.exact
            if r.id in ids:
                steps+=1;moved+=r.base if how=='grid' else r.exact
                skipped+=r.wire
                assert r.prefix_tokens>=r.prev
                near+=r.W-r.prev+1
                continue
            cover=max(t.grid[k] for k in before)
            if how=='exact':cover=max(cover,max(t.exact[k] for k in before))
            work+=r.W-cover
            extra+=r.W-cover-(r.base if how=='grid' else r.exact)
            before.append(t.k)
            wire+=r.wire
    assert len(ids)==steps and orig-work==moved-extra
    return dict(moved=steps,P0=orig,P1=work,P_moved=moved,P_later=extra,P_saved=orig-work,
                D_added=near,B_saved=skipped,B_after=wire)
def main(out):
    cases,j=classify(out)
    write(cases,out,'warm_cases')
    summary=[];measure=[];imp=[]
    chains=load(out)
    for (series,arm),g in cases.groupby(K[:2]):
        jobs=j[(j.series==series)&(j.arm==arm)]
        for lim in [512,2048,65536]:
            v=g[g.enough&(g.new_input<=lim)]
            u=v[v.gen==0]
            l=dict(series=series,arm=arm,lim=lim)
            summary.append(l|dict(n=len(g),hot=g.hot.sum(),room=g.enough.sum(),short=len(v),
                waiting=len(u),busy=len(v)-len(u),empty=(u.live==0).sum(),pending=(u.pend>0).sum(),
                post_also=((u.pend>0)|(u.post0>0)).sum(),pending_write=(u.write>0).sum(),
                waiting_recv=(u.recv>0).sum(),no_pend=((u.live==0)&(u.post0==0)).sum(),
                B_all=v.B.sum(),B_idle=u.B.sum(),B_empty=u.loc[u.live==0,'B'].sum(),
                remaining_med=u.span.median(),true_med=u.room_only.median(),short_work=v.new_input.sum()))
            if lim<=2048:
                measure.extend(l|x for x in timing(u))
                for key,a in [('hot',v),('no_generation',u),('empty',u[u.live==0])]:
                    for later in (False,True):
                        for how in ('grid','exact'):
                            imp.append(l|dict(choice=key,full=later,how=how)|replay(jobs,chains,set(a.id),later,how))
    write(summary,out,'warm_case_total');write(measure,out,'warm_intervals');write(imp,out,'warm_work')
    print(pd.DataFrame(summary).query('lim==512').round(3).to_string(index=False))
    print(pd.DataFrame(measure).query('series=="pilot" and arm=="B" and lim==512').round(3).to_string(index=False))
if __name__=='__main__':main(Path(sys.argv[1]))
