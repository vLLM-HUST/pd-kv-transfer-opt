"""Check selective release certificates without importing an optimizer or simulator.
For the early-tail upper bound, find disjoint over-capacity sets and sum necessary losses.
Validate all base small-first traces at original release times and claimed earlier windows.
"""
from pathlib import Path
from collections import defaultdict,Counter
import sys,bisect,math
import numpy as np,pandas as pd
B=53166080
def upper(r,t,z,rate,hold):
    latest={k:(max(v.received_ns for v in pair) if hold else 10**16) for k,pair in r.items()}
    amounts=[];solo={};end={}
    for k,pair in r.items():
        parts=sorted((tm,n*8) for v in pair for tm,n in [(v.queued_ns,B),(v.pull_ns,v.wire_B-B)] if n)
        needed=max(rate*a+sum(n for tm,n in parts if tm>=a) for a,_ in parts)
        early=math.ceil(needed/rate)
        n=sum(x>=early for x in t[k])
        assert z[k].single==n and z[k].earliest==early
        solo[k]=n
        end[k]=t[k][-n] if n else latest[k]
        amounts.extend((tm,k,bits) for tm,bits in parts)
    M=sum(solo.values());best=sum(x.credit for x in z.values())
    if best==M:return []
    amounts.sort(reverse=True)
    violated=[]
    for e in sorted(set(end.values())-{10**16}|set(y for x in t.values() for y in x)):
        bag=set();cost=0
        for a,k,bits in amounts:
            if end[k]>e:continue
            bag.add(k);cost+=bits
            if cost<=rate*(e-a):continue
            active={x for x in bag if latest[x]>e}
            # Losing the earliest deadline can be insufficient. Must go *past* e.
            penalty=min(solo[x]-len(t[x])+bisect.bisect_right(t[x],e) for x in active)
            violated.append((penalty,a,e,cost,tuple(sorted(bag)),tuple(sorted(active))))
    seen=set();rows=[]
    for v,a,b,total,all_ids,active in sorted(violated,reverse=True):
        if seen.intersection(active):continue
        assert v>0
        seen.update(active)
        rows.append(dict(begin=a,end=b,bits=total,available=rate*(b-a),loss=v,all_ids=' '.join(all_ids),
                         adjustable=' '.join(active)))
    assert best+sum(x['loss'] for x in rows)==M,(M,best,rows)
    return rows

def schedule(segments,r,t,z,rate,hold):
    expected=Counter()
    for k,x in z.items():
        assert x.drops==len(t[k]) and 0<=x.credit<=x.single
        cut=t[k][-x.credit] if x.credit else max(m.received_ns for m in r[k]) if hold else -1
        assert x.first_credit==cut
        if cut<0:continue
        for v in r[k]:
            expected[k,v.queued_ns]+=8*B;expected[k,v.pull_ns]+=8*(v.wire_B-B)
    last=0;got=Counter()
    for h in segments.itertuples():
        assert h.deadline_ns==z[h.id].first_credit
        assert h.begin_ns>=max(last,h.release_ns) and h.begin_ns<h.end_ns<=h.deadline_ns
        last=h.end_ns;got[h.id,h.release_ns]+=rate*(h.end_ns-h.begin_ns)
    assert got==expected
    return sum(got.values())

def actual(segments,r,t,z,rate,pref):
    prior=0;work=Counter();last={};eager=Counter()
    req={(v.id,v.rank):v for pair in r.values() for v in pair}
    for h in segments.itertuples():
        uid=h.id,h.rank;v=req[uid];a,b=h.start,h.end
        assert prior<=a<b and a>=rate*1000*v.queued_ns
        prior=b
        # Check strict priority for every ordinary task. No priorities on future work.
        avail=[u for u,y in req.items() if rate*1000*y.pull_ns<=a and work[u]<y.wire_B*8000]
        if h.early:
            assert not avail and pref and b<=rate*1000*v.pull_ns
            q=[u for u,y in req.items() if y.rank==h.rank and y.decode==v.decode and y.queued_ns*rate*1000<=a<y.pull_ns*rate*1000]
            assert q and v.queued_ns==min(req[u].queued_ns for u in q)
            eager[uid]+=b-a;assert eager[uid]<=8000*B
        else:
            assert uid==min(avail,key=lambda u:(req[u].wire_B,req[u].pull_ns,u))
        assert not any(a<y.pull_ns*rate*1000<b for y in req.values())
        work[uid]+=b-a
        last[uid]=(b+rate*1000-1)//(rate*1000)
    assert all(work[u]==y.wire_B*8000 for u,y in req.items())
    for k,y in z.items():
        assert y.first==last[k,0] and y.second==last[k,1] and y.land==max(y.first,y.second)
        assert y.credit==sum(tm>=y.land for tm in t[k])
        assert y.eager_millibits==eager[k,0]+eager[k,1]
    return sum(eager.values())/8e12
def check_gaps(segments,r,z,rate):
    req={(v.id,v.rank):v for pair in r.values() for v in pair}
    seq=sorted((v.pull_ns*rate*1000,v.received_ns*rate*1000) for v in req.values())
    now=0;paid=Counter()
    for h in segments.itertuples():
        v=req[h.id,h.rank]
        assert now<=h.begin<h.end<=v.pull_ns*rate*1000 and h.begin>=v.queued_ns*rate*1000
        assert not any(a<h.end and b>h.begin for a,b in seq)
        now=h.end;paid[h.id,h.rank]+=h.end-h.begin
    for k,x in z.items():
        assert 8000*x.early==sum(paid[k,i] for i in [0,1])
        assert x.fully==int(all(paid[k,i]==8000*B for i in [0,1]))
    return sum(x.fully for x in z.values())
def main(folder):
    get=lambda nm:pd.read_csv(folder/(nm+'.csv'))
    frame={q:get(q) for q in ['inflight_ranks','ceiling_steps','front_segments','front_events',
          'guarded_segments','guarded_events','prior_segments','prior_events','guarded_summary']}
    proof=[]
    for (s,a),y in frame['inflight_ranks'].groupby(['series','arm']):
        r={k:sorted(list(g.itertuples()),key=lambda v:v.rank) for k,g in y.groupby('id')}
        u=lambda nm:frame[nm][(frame[nm].series==s)&(frame[nm].arm==a)]
        rate=5 if a=='A' else 1
        t=defaultdict(list)
        for x in u('ceiling_steps').itertuples():t[x.id].append(x.sample_ns)
        for g in t.values():assert g==sorted(set(g))
        key=lambda q:{v.id:v for v in q.itertuples()}
        for mode,hold in [('share',False),('hold',True)]:
            z=key(u('front_events').query('mode==@mode'));assert set(z)==set(r)
            v=schedule(u('front_segments').query('mode==@mode'),r,t,z,rate,hold)
            rows=upper(r,t,z,rate,hold)
            proof.extend(dict(series=s,arm=a,mode=mode,**x) for x in rows)
            print(s,a,mode,v,'loss',sum(x['loss'] for x in rows))
        for p in ['pull','tail']:
            z=key(u('guarded_events').query('policy==@p'));assert set(z)==set(r)
            e=actual(u('guarded_segments').query('policy==@p'),r,t,z,rate,p=='tail')
            row=u('guarded_summary').query('policy==@p and case==0 and depth<=1').iloc[0]
            assert math.isclose(e,row.early_GB) and row.credit==sum(x.credit for x in z.values())
            print(s,a,p,round(e,4),row.credit)
        print('entirely inside old gaps',check_gaps(u('prior_segments'),r,key(u('prior_events')),rate))
    pd.DataFrame(proof).to_csv(folder/'front_cuts.csv',index=False)
if __name__=='__main__':main(Path(sys.argv[1]))
