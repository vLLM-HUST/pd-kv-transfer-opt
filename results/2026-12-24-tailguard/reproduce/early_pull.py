"""Constructive link-only baselines on the *observed* arrival and service clocks.
All successful jobs transmitted. Rule sees only own released pieces and queue arrival.
Explicit upper envelope uses all missing bytes at admission. Never a serving run.
"""
from pathlib import Path
from collections import defaultdict,Counter
from types import SimpleNamespace as NS
import sys,heapq,bisect
import numpy as np,pandas as pd

STATE=64389120
PAGE=41943040
TAIL=STATE+PAGE
NSPS=10**9

def records(folder):
    f=lambda n:pd.read_csv(folder/n)
    p=f('plan.csv').sort_values(['session','turn'])
    # W of the last completed prompt + last output length bounds the historical
    # positions ever touched. This overestimates reusable history after a rewrite.
    p['extent']=(p.prev+p.prev_out).groupby(p.session).cummax()
    p['past_input']=p.prev.groupby(p.session).cummax()
    p['maxnew']=(p.W//2048-p.extent//2048).clip(lower=0)
    p['innew']=(p.W//2048-p.past_input//2048).clip(lower=0)
    p=p.set_index('id')
    j=f('inflight_jobs.csv')
    r=f('inflight_ranks.csv')
    o=f('overlap_events.csv').query("population=='common'")
    t=f('inflight_items.csv.gz')
    e=f('ceiling_events.csv')
    for (s,a),g in j.groupby(['series','arm']):
        use=lambda x:x[(x.series==s)&(x.arm==a)]
        orows=use(o)
        assert not orows.id.duplicated().any()
        samples={key:sorted(set(y.sample_ns)) for key,y in use(t)[use(t).id.isin(orows.id)].groupby('decode')}
        old={x.id:x for x in orows.itertuples()}
        rank={(x.id,x.rank):x for x in use(r).itertuples()}
        z=use(e).set_index('id')
        jobs=[]
        for x in g.sort_values('queued_ns').itertuples():
            p0=p.loc[x.id]
            assert p0.W%2048 and x.wire_B==p0.wire and x.prompt==p0.W+1
            assert 0<=p0.maxnew<=p0.innew<=p0.pages-1
            y=old.get(x.id,None)
            w=z.loc[x.id]
            # Late-set representation independent of any new order.
            times=samples[x.decode][max(0,y.prev_idx+1-x.out):y.prev_idx+1] if y else []
            remains=lambda at:len(times)-bisect.bisect_right(times,at)
            h=remains(w.header_ns);l=remains(w.land_ns)
            assert h==w.at_header and l==w.at_land and h-l==w.drops
            assert tuple(rank[x.id,k].wire_B*2 for k in [0,1])==(x.wire_B,x.wire_B)
            size=dict(pull=0,state=STATE,tail=TAIL,extent=TAIL+int(p0.maxnew)*PAGE,
                         input=TAIL+int(p0.innew)*PAGE,all=x.wire_B)
            jobs.append(NS(id=x.id,r=x,rank=[rank[x.id,k] for k in [0,1]],size=size,times=times,
                common=int(y is not None),h=int(h),l=int(l),lost=int(h-l),target=int(w.land_ns),
                hbm=max(rank[x.id,k].pull_ns for k in [0,1]),base_ready=x.ready_ns))
        yield s,a,jobs

def split(jobs,policy,prep):
    pieces=[]
    for j,x in enumerate(jobs):
        for k,v in enumerate(x.rank):
            eager=x.size[policy]//2
            assert eager<=v.wire_B
            # offset from each stage's own call, never a transfer prior to eligibility.
            for name,at,amount in [('early',v.queued_ns,eager),('late',v.pull_ns,v.wire_B-eager)]:
                if amount:
                    extra=v.first_ns-v.pull_ns if prep<0 else int(1e6*prep)
                    pieces.append((at+extra,j,k,name,amount))
    return sorted(pieces)

def send(jobs,policy,order,milli,prep,collect=False):
    # Exact integer clock in ps * milli-Gbps / 1000, i.e. nanoseconds*milli.
    # Queue discipline may preempt at releases; original software chunks are not modeled.
    assert order in ['arrival','old','late','small']
    t=0;pending=[];end=defaultdict(int);log=[]
    pieces=split(jobs,policy,prep)
    src=iter(pieces);head=next(src,None)
    busy=0;first={};maxlive=0
    while head or pending:
        if not pending:t=max(t,head[0]*milli)
        while head and head[0]*milli<=t:
            r,j,k,label,n=head
            score=dict(arrival=r,old=jobs[j].rank[k].queued_ns,late=int(label=='early'),small=n)[order]
            heapq.heappush(pending,(score,r,j,k,label,n*8000));head=next(src,None)
        maxlive=max(maxlive,len(pending))
        key,r,j,k,label,bits=heapq.heappop(pending)
        count=bits if not head else min(bits,head[0]*milli-t)
        assert count>0 and t>=r*milli
        if (j,k,label) not in first:first[j,k,label]=t//milli
        if collect:log.append(dict(id=jobs[j].id,rank=k,part=label,release_ns=r,
                                start_tick=t,end_tick=t+count,milli=milli))
        t+=count;busy+=count
        if bits>count:heapq.heappush(pending,(key,r,j,k,label,bits-count))
        else:end[j,k,label]=(t+milli-1)//milli
    assert busy==sum(x.r.wire_B*8000 for x in jobs)
    assert len(end)==len(pieces)
    return end,first,log,maxlive

def account(jobs,policy,order,milli,prep,collect=False):
    end,first,log,maxlive=send(jobs,policy,order,milli,prep,collect)
    records=[];spans=[];span2=[]
    for j,x in enumerate(jobs):
        arrivals=[];gate=[];write=[];eager=x.size[policy]//2
        for k,v in enumerate(x.rank):
            a=max(end.get((j,k,'early'),0),end.get((j,k,'late'),0))
            # Always wait for the rank's original local restore when calculated.
            u=max(a,v.pull_ns)
            arrivals.append(a);gate.append(u);write.append(u+v.ready_ns-v.received_ns)
            if eager:
                at=first[j,k,'early'];b=max(u,write[-1])
                assert b>at
                spans.extend([(at,eager),(b,-eager)])
                span2.extend([(v.queued_ns,eager),(b,-eager)])
        last=max(arrivals)
        def remain(t):return len(x.times)-bisect.bisect_right(x.times,t)
        def delta(t):return min(x.h,remain(t))-x.l
        net=delta(last)
        gated=delta(max(gate))
        fixed=delta(max(write))
        full_new=remain(max(write))
        ref=remain(x.base_ready)
        margin=(last-x.target)/1e6
        records.append(dict(id=x.id,common=x.common,bytes=x.r.wire_B,eager=2*eager,lost=x.lost,
             release0=x.rank[0].queued_ns,release1=x.rank[1].queued_ns,gate0=x.rank[0].pull_ns,
             gate1=x.rank[1].pull_ns,finish0=arrivals[0],finish1=arrivals[1],measured=x.target,
             late_ms=margin,credit=max(0,net),additional=max(0,-net),net=net,gate_credit=max(0,gated),
             gated=gated,after=max(0,fixed),write0=write[0],write1=write[1],
             exposed=full_new-ref,ready_cover=ref,new_cover=full_new,
             new_ready_ms=(max(write)-x.base_ready)/1e6))
    def peak(sp):
        pos=mx=0
        for _,n in sorted(sp):pos+=n;mx=max(pos,mx)
        assert pos==0
        return mx
    v=pd.DataFrame(records)
    info=dict(n=len(v),rate=milli/1000,prep_ms=prep,policy=policy,order=order,max_live=maxlive,
           peak_B=peak(spans),reserved_B=peak(span2),late=(v.late_ms>0).sum(),later_ready=(v.new_ready_ms>0).sum(),
           worst_ms=v.late_ms.max(),median_ms=v.late_ms.median(),q95_ms=v.late_ms.quantile(.95),
           ready95_ms=v.new_ready_ms.quantile(.95),ready50_ms=v.new_ready_ms.median())
    for field in ['bytes','eager','lost','credit','additional','net','gate_credit','gated','after','exposed','ready_cover','new_cover']:
        info[field]=int(v[field].sum())
    return info,records,log
def matrix(s,a):
    normal=1000 if a=='B' else 5000
    for b,prep in [(normal,0),(normal,100),(normal,300),(normal,-1)] + (
        [(877 if a=='B' else 1805,h) for h in [0,100,300,600,-1]] if s=='pilot' else []):
        for policy in ['pull','state','tail','extent','input','all']:
            for order in ['arrival','old','late','small']:
                if policy in ['pull','all'] and order=='late':continue
                yield policy,order,b,prep
def main(folder):
    agg=[];job=[];flow=[]
    for s,a,jobs in records(folder):
        for i,(policy,order,b,prep) in enumerate(matrix(s,a)):
            log=(i==0 or (order in ['old','arrival'] and policy in ['tail','extent','all','pull'] and prep in [0,300] ))
            lab=dict(series=s,arm=a,case=i)
            info,rec,segs=account(jobs,policy,order,b,prep,log)
            agg.append(lab|info|dict(logged=int(log)))
            if log:
                job.extend(lab|z for z in rec);flow.extend(lab|z for z in segs)
        print(s,a,len(agg),flush=True)
    for name,data in [('summary',agg),('jobs',job),('segments',flow)]:
        pd.DataFrame(data).to_csv(folder/('early_'+name+'.csv'),index=False)
    f=pd.DataFrame(agg)
    print(f[(f.series=='pilot')&(f.arm=='B')&(f.rate==1)&(f.prep_ms==0)&(f.order=='old')].to_string(index=False))
if __name__=='__main__':main(Path(sys.argv[1]))
