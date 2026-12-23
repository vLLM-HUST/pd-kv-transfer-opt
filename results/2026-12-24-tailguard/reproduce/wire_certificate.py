"""Integer certificate for the four original rate/clock pairs. No optimizer, no wire_ceiling imports.
If an interval cannot absorb all jobs released within it whose deadlines are within it,
at least one entire request among them has to drop that deadline. Branch over those
alternatives. Proving 'no feasible score higher than supplied schedule' only needs
necessary inequalities. Positive certificates checked directly from serialized segments.
"""
import sys,bisect,itertools
from functools import lru_cache
from pathlib import Path
from collections import Counter
import pandas as pd

def check_segments(g,s,mode,rate):
    paid=Counter();expected=Counter();last=0
    for x in g.itertuples():
        n=getattr(x,mode);d=getattr(x,mode+'_cut_ns')
        if not n:
            if mode=='share':assert d==-1;continue
            assert d==x.land_ns
        for r in [x.r0_ns,x.r1_ns]:
            expected[x.id,r,d]+=x.bytes*4
    for w in s[s['mode']==mode].itertuples():
        assert last<=w.begin_ns<w.end_ns and w.release_ns<=w.begin_ns and w.end_ns<=w.deadline_ns
        assert w.paid_ns==w.end_ns-w.begin_ns
        last=w.end_ns
        paid[w.id,w.release_ns,w.deadline_ns]+=w.paid_ns*rate
    assert expected==paid and all(k>0 for k in expected.values())
    return len(paid),sum(paid.values())

def check_targets(g,u,v,t,rate):
    tg={x.id:[] for x in g.itertuples()};samp={}
    for key,a in t[t.id.isin(g[g.common==1].id)].groupby('decode'):
        samp[key]=sorted(set(map(int,a.sample_ns)))
    for key,a in u[u.population=='common'].groupby('decode'):
        seq=samp[key];prev=-1
        for x in a.sort_values('first_step').itertuples():
            right=min(prev+1,bisect.bisect_right(seq,x.both_land))
            left=max(prev+1-x.out,bisect.bisect_right(seq,x.both_header))
            tg[x.id]=seq[left:right] if left<right else []
            assert len(tg[x.id])==x.during_tcp
            prev=max(prev,bisect.bisect_left(seq,x.last_item_ns))
    for x in g.itertuples():
        k=tg[x.id]
        assert len(k)==x.drops and x.drops==x.at_header-x.at_land
        assert x.r0_ns==v[x.id,0].pull_ns and x.r1_ns==v[x.id,1].pull_ns
        assert x.bytes==2*v[x.id,0].wire_B==2*v[x.id,1].wire_B
        assert x.land_ns==max(v[x.id,i].received_ns for i in [0,1])
        assert x.header_ns==max(v[x.id,i].first_ns for i in [0,1])
        assert rate*x.earliest_ns==max(min(x.r0_ns,x.r1_ns)*rate+8*x.bytes,max(x.r0_ns,x.r1_ns)*rate+4*x.bytes)
        assert x.solo==sum(a>=x.earliest_ns for a in k)
        for m in ['solo','share','hold']:
            n=getattr(x,m)
            assert 0<=n<=x.solo
            if n:assert k[-n]==getattr(x,m+'_cut_ns')
    return tg

def split(g,mode,tg):
    now=-1;items=[]
    for x in sorted(g.itertuples(),key=lambda w:min(w.r0_ns,w.r1_ns)):
        if mode=='share' and not x.solo:continue
        if items and min(x.r0_ns,x.r1_ns)>=now:
            yield items;items=[]
        items.append(x)
        now=max(now,x.land_ns if mode=='hold' else tg[x.id][-1])
    if items:yield items

def certify(items,mode,targets,rate):
    score=sum(getattr(x,mode) for x in items)
    sizes=tuple(int(x.bytes*4) for x in items)
    releases=sorted(((r,j) for j,x in enumerate(items) for r in (x.r0_ns,x.r1_ns)),reverse=True)
    latest=tuple(x.land_ns if mode=='hold' else 10**15 for x in items)
    tm=tuple(targets[x.id] for x in items)
    # For any interval [s,d], take just ranks with release >=s and deadline <=d.
    # If they are over capacity, some credited deadline must move beyond d.
    @lru_cache(None)
    def bound(q):
        if sum(q)<=score:return True
        end=tuple(tm[j][-k] if k else latest[j] for j,k in enumerate(q))
        best=None;choices=None
        for d in sorted(set(end)-{10**15}):
            need=0;opts=set()
            for r,j in releases:
                if end[j]>d:continue
                need+=sizes[j]
                if latest[j]>d:opts.add(j)
                if need>rate*(d-r):
                    if not opts:return True # fixed requirement itself impossible
                    replacements=[(p,len(tm[p])-bisect.bisect_right(tm[p],d)) for p in opts]
                    key=(len(opts),-min(q[p]-n for p,n in replacements))
                    if best is None or key<best:best=key;choices=replacements
                    break
        if choices is None:raise RuntimeError(('uncertified',mode,score,q))
        for j,new in choices:
            assert new<q[j]
            assert bound(q[:j]+(new,)+q[j+1:])
        return True
    top=tuple(int(x.solo) for x in items)
    assert bound(top)
    return dict(n=len(items),solo=sum(top),certified=score,nodes=bound.cache_info().misses,
                pruned=bound.cache_info().hits,ids=' '.join(x.id for x in items))
def main(folder):
    def read(name):return pd.read_csv(folder/name)
    g=read('ceiling_events.csv')
    n,s,r,u,w,t=map(read,['ceiling_summary.csv','ceiling_schedule.csv','inflight_ranks.csv',
                            'overlap_events.csv','ceiling_steps.csv','inflight_items.csv.gz'])
    proofs=[]
    for (series,arm),a in g.groupby(['series','arm']):
        def one(b):return b[(b.series==series)&(b.arm==arm)]
        b=one(n).query('case==0').iloc[0]
        rate={'A':5,'B':1}[arm]
        v={(x.id,x.rank):x for x in one(r).itertuples()}
        assert len(v)==2*len(a)
        tg=check_targets(a,one(u),v,one(t),rate)
        assert sum(map(len,tg.values()))==b.in_flight and a.solo.sum()==b.solo
        assert sorted((i,d,len(z)-k) for i,z in tg.items() for k,d in enumerate(z))==sorted(
            (x.id,x.sample_ns,x.credit) for x in one(w).itertuples())
        for mode in ['share','hold']:
            nr,bits=check_segments(a,one(s),mode,rate)
            parts=[certify(j,mode,tg,rate) for j in split(a,mode,tg)]
            high=sum(p['certified'] for p in parts)
            assert high==int(b[mode])==a[mode].sum()
            print(series,arm,mode,len(parts),nr,bits,sum(x['nodes'] for x in parts),high,flush=True)
            proofs.extend(dict(series=series,arm=arm,mode=mode,**x) for x in parts)
    pd.DataFrame(proofs).to_csv(folder/'ceiling_proof.csv',index=False)
if __name__=='__main__':main(Path(sys.argv[1]))
