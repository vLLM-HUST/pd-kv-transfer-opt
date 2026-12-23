"""A link-only construction. New bytes can start early, but all pull-eligible traffic
has strict priority. No claim on a closed loop or on P/D endpoint service.
All jobs, including the unmatched, have to finish. Integer bit accounting.
"""
from pathlib import Path
from collections import defaultdict,Counter
import bisect,sys
import pandas as pd,numpy as np
from early_pull import records,TAIL,STATE,PAGE

def run(g,policy='tail',depth=1,milli=1000,prep=0,order='small',chunk=0,log=False):
    events=[];info={};out=[];todo=set();wait=defaultdict(list)
    for j,x in enumerate(g):
        for k,v in enumerate(x.rank):
            uid=(j,k)
            # Vertical offset applied to all releases within a case.
            t=int(prep*10**6) if prep>=0 else v.first_ns-v.pull_ns
            events.extend([((v.queued_ns+t)*milli,0,uid),((v.pull_ns+t)*milli,1,uid)])
    events.sort(reverse=True)
    now=0;need={};paid=Counter();eager=Counter();stopped={};done={};orig={};at={};size={};calls=0
    # State is revealed by the two events of each task; size used by priority only at pull.
    while events or todo:
        if events and not todo and not any(wait.values()):now=max(now,events[-1][0])
        while events and events[-1][0]<=now:
            t,tag,u=events.pop()
            j,k=u;x=g[j]
            stream=(x.r.decode,k)
            if not tag:
                orig[u]=t
                wait[stream].append(u)
                # tail: fixed amount; extent: past context lengths; all: oracle
                need[u]=x.size[policy]*4000
            else:
                wait[stream].remove(u)
                at[u]=t
                size[u]=x.rank[k].wire_B*8000
                assert need[u]<=size[u]
                need[u]=size[u]-paid[u]
                if need[u]:todo.add(u)
                else:assert u in done
        nxt=events[-1][0] if events else 10**20
        if todo:
            u=min(todo,key=lambda y:((size[y] if order=='small' else 0),at[y],y))
            early=0
        else:
            eligible=[v for q in wait.values() for v in q[:depth] if need[v]]
            if not eligible:
                if not events:break
                now=nxt;continue
            u=min(eligible,key=lambda y:(orig[y],y));early=1
        n=need[u]
        if chunk and early:
            c=chunk*8000
            # Stop early work at its next chunk boundary after a new event.
            n=min(n,((nxt-now+c-1)//c)*c)
        else:n=min(n,nxt-now)
        assert n>0
        if log:out.append(dict(id=g[u[0]].id,rank=u[1],early=early,start=now,end=now+n))
        now+=n;need[u]-=n;paid[u]+=n;calls+=1
        if early:eager[u]+=n
        if not need[u]:
            if not early:todo.remove(u)
            done[u]=now
    assert not events and len(done)==len(size)==2*len(g)
    assert paid==size
    # ready service clock always waits for local lookup; no second past service charge.
    end={k:max(a,at[k]) for k,a in done.items()}
    z=[]
    for j,x in enumerate(g):
        due=[(end[j,k]+milli-1)//milli for k in range(2)]
        # To compute transfer delivery (prior to local restore), do not charge a
        # second synthetic prep interval after a fully prefetched job.
        delivered=[(done[j,k]+milli-1)//milli for k in range(2)]
        land=max(delivered)
        ready=max(max(delivered[k],v.pull_ns)+v.ready_ns-v.received_ns for k,v in enumerate(x.rank))
        rem=lambda t:len(x.times)-bisect.bisect_right(x.times,t)
        tally=lambda t:min(x.h,rem(t))-x.l
        now_left=tally(land)
        z.append(dict(id=x.id,total=x.r.wire_B,eager_millibits=eager[j,0]+eager[j,1],
            historical=x.target,first=delivered[0],second=delivered[1],gate0=due[0],gate1=due[1],
            land=land,drops=x.lost,credit=max(0,now_left),further=max(0,-now_left),
            credit100=max(0,tally(max(land,x.hbm)+100_000_000)),
            after_write=max(0,tally(ready)),cover=rem(ready)-rem(x.base_ready),
            late_ns=land-x.target,ready_shift=ready-x.base_ready))
    return pd.DataFrame(z),out

def cases(s,a):
    normal=1000 if a=='B' else 5000
    yield normal,0,'small',0
    yield normal,0,'arrival',0
    yield normal,0,'small',262144
    yield normal,300,'small',0
    if s=='pilot':
        for delay in [0,100,300,600,-1]:yield (877 if a=='B' else 1805),delay,'small',0
def main(folder):
    stats=[];tr=[];jobs=[]
    for s,a,g in records(folder):
        for i,(m,prep,o,c) in enumerate(cases(s,a)):
            for name,depth in [('pull',0),('state',1),('tail',1),('tail',2),('tail',99),('extent',1),('all',1)]:
                log=i==0 and (name=='pull' or (name=='tail' and depth==1))
                v,h=run(g,name,depth,m,prep,o,c,log)
                if name=='pull':ref=v
                assert (v.id==ref.id).all()
                delta=np.maximum(v.first-ref.first,v.second-ref.second)
                if not c:assert (delta<=0).all()
                d=v.land-ref.land
                k=dict(series=s,arm=a,case=i,policy=name,depth=depth)
                u=dict(**k,milli=m,prep=prep,order=o,chunk=c,n=len(v),sent=v.total.sum(),early_GB=v.eager_millibits.sum()/8e12,
                    earlier=int((d<0).sum()),later=int((d>0).sum()),later_rank=int((delta>0).sum()),
                    worst_rank_ms=delta.max()/1e6,late=(v.late_ns>0).sum(),worst_actual_ms=v.late_ns.max()/1e6,
                    p95_actual_ms=v.late_ns.quantile(.95)/1e6,median_actual_ms=v.late_ns.median()/1e6,
                    p50_ms=d.median()/1e6,p10_ms=d.quantile(.1)/1e6,
                    **{f:v[f].sum() for f in ['drops','credit','further','credit100','after_write','cover']})
                stats.append(u)
                if log:
                    jobs.append(v.assign(**k))
                    tr.extend(k|z for z in h)
            if i==0 and s=='pilot':print(pd.DataFrame(stats[-7:]).T.to_string())
    for name,obj in [('summary',pd.DataFrame(stats)),('events',pd.concat(jobs)),('segments',pd.DataFrame(tr))]:
        obj.to_csv(folder/f'guarded_{name}.csv',index=False)
if __name__=='__main__':main(Path(sys.argv[1]))
