"""Independent ledger checks. Every turn, rank, link and step is validated in representative cases.
For every exported row: reconstruct tool causality, actor occupations, original resource budgets,
WAN bytes and total output, independently recompute the critical chain.
"""
from collections import Counter,defaultdict
from decimal import Decimal
from dataclasses import replace
from pathlib import Path
from bisect import bisect_right
import sys,math
import pandas as pd,numpy as np
from four_suite import cohort,summarize
from four_way import Settings,run,Replicas,TAIL
from audit import STATE,ATT,PAGE
EPS=1e-6

def cap(intervals,limit,slots):
    edges=[]
    for a,b,n in intervals:
        assert b>a and n>=0
        edges.extend([(a,n,1),(b,-n,-1)])
    used=stock=mx=rows=0
    for t,d,k in sorted(edges):
        used+=d;stock+=k
        assert 0<=used<=limit and 0<=stock<=slots,(t,used,limit,stock,slots)
        mx=max(mx,used);rows=max(rows,stock)
    assert used==stock==0
    return mx,rows

def validate_records(folder):
    table=pd.read_csv(folder/'four_primary.csv').set_index('idx')
    js=pd.read_csv(folder/'four_jobs.csv')
    # Preserve the exported decimal times. In binary, 13.707579705 + 0.018
    # rounds above 13.725579705, reversing release and admission at a tie.
    exact=pd.read_csv(folder/'four_jobs.csv',usecols=['admitted','last'],
                      dtype=str,keep_default_na=False)
    assert len(js)==len(exact)
    plan=pd.read_csv(folder/'plan.csv').set_index('id')
    d=pd.read_csv(folder/'inflight_jobs.csv')
    results=[]
    for idx,g in js.groupby('idx'):
        c=table.loc[idx];whole=c.placement in ['whole','pinned']
        a=d[(d.series=='pilot')&(d.arm==('B' if c.cohort=='slow' else 'A'))]
        seeds=a.groupby('id').submit_ns.first()
        roots={};mandatory=set()
        for s,b in plan.groupby('session'):
            first=b[b.turn==b['first']].index[0];roots[s]=seeds.loc[first]/1e9
            if c.cohort in ['short','slow']:mandatory.update(set(b.index)&set(a.id))
            elif c.cohort=='regular':mandatory.update(b[~b.end17].index)
            elif c.cohort=='all':mandatory.update(b.index)
        assert not g.id.duplicated().any() and set(g.session)==set(roots)
        if mandatory:assert mandatory==set(g.id)
        jobs=set(g.id)
        assert g.output.sum()==c.out and g.shape[0]==c.n
        output=g.output.sum();clock=g.at_end.max();tokens=0
        assert abs(clock-c.span)<EPS and abs(c.tps-output/clock)<EPS
        assert abs((g.at_first-g.submit).quantile(.90)-c.tt90)<EPS
        total_max=0;dur=0
        for sk,z in g.groupby('session'):
            z=z.sort_values('position');gap=roots[sk];work=gap
            original=plan[plan.session==sk]
            assert len(set(z.hP))==len(set(z.hD))==1
            for t,r in enumerate(z.itertuples()):
                u=plan.loc[r.id]
                assert r.position==t==u.turn-u['first'] and r.turn==u.turn
                assert r.output==u.target_tokens and r.W==u.W and r.base==u.base
                if t:
                    elapsed=u.tool_gap_s+c.fixed_gap
                    gap+=elapsed;work+=elapsed
                assert abs(r.submit-gap)<EPS,(r.id,r.submit,gap)
                assert r.submit<c.cutoff and r.submit<=r.p_start<=r.first<=r.last<=r.at_end+EPS
                assert r.first<=r.at_first<=r.at_end+EPS and r.p_start<=r.p_end<=r.p_free+EPS
                gap=r.at_end;work+=r.at_end-r.submit
                tokens+=u.target_tokens
                assert r.cross==(r.hP!=r.hD)
                assert r.request_B==4*(u.W+1)*int(r.hP+r.hD>0)
                assert r.reply_B==4*r.output*r.hD
                assert r.p_reserve>=math.ceil(u.W/PAGE)+3+3*max(1,math.ceil(u.base/4096)-1)
                if whole:
                    assert r.wire==0 and r.P==r.D and r.hP==r.hD
                    assert abs(r.last-r.first-(r.output-1)*c.replica_step)<EPS
                else:
                    assert r.wire==u.wire and r.p_end<=r.submit_d<=r.admitted<=r.stage_done<=r.both_ready<=r.first_run<=r.first
                    assert abs(r.p_free-(r.stage_done if c.early_return else r.both_ready)-c.receipt)<EPS
                    assert r.d_reserve>=math.ceil((u.W+r.output)/PAGE)+3
            assert abs(work-z.at_end.max())<EPS
            total_max=max(total_max,work)
            if c.cohort=='span300' and len(z)<len(original):
                assert gap+c.fixed_gap+original.iloc[len(z)].tool_gap_s>=c.cutoff-EPS
        assert abs(total_max-clock)<EPS and output==tokens
        assert g.wire.sum()==c.full_bytes and g[g.cross==1].wire.sum()==c.cross_bytes
        for i in range(2):
            b=g[(g.hP==i)&(g.hD!=i)].wire.sum()+g['request_B' if i==0 else 'reply_B'].sum()
            assert b==c['wan01' if i==0 else 'wan10']
            assert g[(g.hP==i)&(g.hD==i)].wire.sum()==c['local'+str(i)]
            assert b*8/1e9<=c.span*c.wide+EPS
        pm=dm=0
        for p,z in g.groupby('P'):
            peak,_=cap(list(zip(z.p_start,z.p_free,z.p_reserve)),c.p_cap,1 if whole else c.max_slots)
            pm=max(peak,pm)
            cap(list(zip(z.p_start,z.p_end,z.p_reserve)),c.p_cap,1)
        if not whole:
            for dk,z in g.groupby('D'):
                times=exact.loc[z.index]
                latency=Decimal(str(c.d_free))
                intervals=[(Decimal(a),Decimal(b)+latency,n) for a,b,n in
                           zip(times.admitted,times['last'],z.d_reserve)]
                peak,_=cap(intervals,c.d_cap,c.max_slots)
                dm=max(dm,peak)
        assert (pm,dm)==(c.Ppeak,c.Dpeak)
        results.append(dict(idx=idx,method=c.placement,variant=c.variant,cohort=c.cohort,n=len(g),
            output=tokens,span=clock,peak_p=pm,peak_d=dm,last=g.iloc[g.at_end.argmax()].id))
    return pd.DataFrame(results)

def grant_check(sim):
    w=sim.clock if hasattr(sim,'clock') else sim.w
    parts=defaultdict(list);amounts=Counter();payments=Counter()
    for link,k,start,n,label in w.offers:
        assert k not in amounts
        amounts[k]=n;parts[link].append((start,k,n,label))
    service=defaultdict(list)
    for link,k,a,b,n,demand,label in w.grants:
        assert a<b and n>0
        service[link,a,b].append((k,n,demand));payments[k]+=n
    assert all(abs(payments[k]-n)<.01 for k,n in amounts.items())
    pending=defaultdict(dict);stop=Counter()
    for link,offers in parts.items():
        credit=w.c.wide*125e6 if link.startswith('wan') else w.c.local*1e9
        index=0
        for a,b in sorted((s,t) for k,s,t in service if link==k):
            if a>stop[link]+1e-8:
                assert not pending[link]
                assert index<len(offers) and abs(a-offers[index][0])<1e-7
            assert a>=stop[link]-1e-8
            while index<len(offers) and offers[index][0]<=a:
                _,k,n,label=offers[index];pending[link][k]=[n,label]
                index+=1
            if index<len(offers):assert b<=offers[index][0]+1e-7
            v=service[link,a,b]
            assert len({k for k,n,d in v})==len(v)
            for k,n,d in v:
                assert abs(n-(b-a)*credit/len(v))<.01
                assert k in pending[link] or n<.02
                if k in pending[link]:
                    pending[link][k][0]-=n
                    if abs(pending[link][k][0])<.001:del pending[link][k]
            stop[link]=b
        assert not pending[link] and index==len(offers)
    return len(w.offers),len(w.grants)

def dispatch_check(sim):
    # Interval integral of busy service independently reconstructed from the dispatch ledger.
    step=sim.steps;rows={x.id:x for x in sim.un}
    items=Counter();steps=Counter();series=defaultdict(list)
    seen={};fin={};last=Counter();c=sim.c;mult=[c.site0_d,c.site1_d]
    for label,i,a,b,old,r,w,ids in step:
        h=sim.dd[int(label[-1])].host
        n=len(ids);assert n-old in (0,1) and 1<=n<=c.max_slots
        steps[label]+=1
        assert i==steps[label] and a>=last[label]-1e-7 and b>a and 0<=w+r<=2
        base=((c.first_busy if old else c.first_idle)+max(0,n-2)*c.extra if n>old
              else c.solo+(n-1)*c.extra+max(0,n-2)*c.extra3)
        assert abs(b-a-(base*mult[h]+c.write_overlap*(c.writer*w+c.reader*r)))<1e-7
        for k in ids:
            assert label==rows[k].dec.label and a>=rows[k].ready
            if not items[k]:seen[k]=b
            else:assert abs(fin[k]-a)<1e-7
            items[k]+=1;fin[k]=b
        last[label]=b;series[label].append((a,b))
    for k,x in rows.items():
        assert items[k]==x.data.output and abs(seen[k]-x.first)<1e-7 and abs(fin[k]-x.last)<1e-7
        assert x.ready==max(x.rdy) and x.stage_done==max(n.hdr for y in x.pieces for n in y.parts)
    def integral(pairs):
        arr=np.array(pairs);a=arr[:,0];e=arr[:,1];k=np.r_[0.,np.cumsum(e-a)]
        def paid(t):
            pos=bisect_right(a,t)-1
            return 0. if pos<0 else k[pos]+min(e[pos],t)-a[pos]
        return paid
    busy={key:integral(z) for key,z in series.items()}
    byrank=defaultdict(list);rank_count=0
    for x in sim.un:
        for i,y in enumerate(x.pieces):
            rank_count+=1
            byrank[x.dec.label,i].append((x.start_lane[i],x.rdy[i],x.post))
            assert x.post<=x.start_lane[i]<=y.local_start<=y.demand<=y.merge<=x.rdy[i]
            assert y.merge==max(y.arrival,y.demand) and y.arrival==max(n.land for n in y.parts)
            assert sum(n.bytes for n in y.parts)==x.wire//2 and x.wire==STATE+2*ATT*((x.data.W+2047)//2048-x.old_d)
            for n in y.parts:
                assert x.post<=n.start<n.hdr<=n.land
                if n.early:
                    assert c.opening in ['tail','all']
                    if c.opening=='tail':assert n.bytes==TAIL//2 and x.data.W%2048>0
                else:assert n.start>=y.demand
            z=busy[x.dec.label];dt=z(x.rdy[i])-z(y.merge)
            v=dt/c.busy+(x.rdy[i]-y.merge-dt)/c.idle
            v/=c.write_scale*c.staging*(1 if x.cross else c.shared_local_drag)
            assert abs(v-x.views)<1e-3,(x.id,i,x.views,v)
    for z in byrank.values():
        free=0.
        for start,end,enq in sorted(z):
            assert abs(start-max(enq,free))<1e-6
            free=end
    return rank_count,sum(steps.values()),sum(items.values())
def verify(folder):
    rows=[]
    for name in ['short','regular']:
        for place,op,ret in [('one','serial',False),('local','tail',True),('central','all',True),
                             ('whole','serial',False),('local','serial',False),('pinned','serial',False)]:
            g=cohort(folder,name)
            route=None
            if place=='local' and op=='serial':
                # Cross in both directions on fixed seeds. A deliberately unbalanced stress.
                route={x.session:(1-int(x.home[-1]),int(x.home[-1])) for x in g if x.j==0 and int(x.session[-2:])%3==0}
            c=Settings(opening=op,wide=.877,early_return=ret,track=True)
            sim=run(g,place,c,route);u=summarize(sim)
            n,h=grant_check(sim)
            rr,steps,tokens=(0,u['out'],u['out']) if type(sim)==Replicas else dispatch_check(sim)
            assert tokens==u['out'] and u['steps']==steps
            rows.append(dict(cohort=name,placement=place,opening=op,return_early=ret,mixed=route is not None,
                jobs=len(g),ranks=rr,steps=steps,outputs=tokens,flows=n,grants=h,span=u['span'],throughput=u['tps']))
            print(name,place,op,n,h,rr,steps,tokens,flush=True)
    pd.DataFrame(rows).to_csv(folder/'four_clock_check.csv',index=False)
if __name__=='__main__':
    folder=Path(sys.argv[1])
    if len(sys.argv)<3 or 'ledger' in sys.argv[2:]:verify(folder)
    if len(sys.argv)<3 or 'saved' in sys.argv[2:]:
        d=validate_records(folder);d.to_csv(folder/'four_record_check.csv',index=False)
        print('verified stored records',len(d),d.n.sum())
