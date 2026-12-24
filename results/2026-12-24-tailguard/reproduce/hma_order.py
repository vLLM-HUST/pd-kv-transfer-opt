"""Keep every equal-size transfer on the link. Fixed observed/generated arrival clock.
Demonstrate that number on time can increase at zero throughput gain and a large tail cost.
This does not predict behavior of a real P/D system.
"""
import numpy as np,pandas as pd,sys,itertools
from collections import deque
from pathlib import Path
from audit import write
from hma_queue import clocks,max_accept

def finish(t,s):
    # FCFS, work conserving, fixed input, zero switching time. All rules share this clock.
    v=np.arange(len(t))*s
    return np.maximum.accumulate(t-v)+v+s

def assign(t,c,s,d,cap):
    n=len(t);past=deque();fresh=deque();new=0
    order=np.empty(n,dtype=int)
    # A deadline measured from arrival. Each transfer is the same size.
    # Each opportunity starts when the previous transfer ends or on next arrival.
    for k,end in enumerate(c):
        start=end-s
        while new<n and t[new]<=start+1e-8:
            fresh.append(new);new+=1
        while fresh and t[fresh[0]]+d<end-1e-8:past.append(fresh.popleft())
        # If the oldest member already slipped cap slots from FIFO, serve it.
        if past and (not fresh or k>=past[0]+cap):order[k]=past.popleft()
        else:order[k]=fresh.popleft()
    assert not fresh and not past and new==n
    slots=np.arange(n)
    assert (slots-order).max()<=cap
    loc=np.empty_like(order);loc[order]=slots
    assert np.array_equal(order[loc],slots)
    assert (c[loc]-s>=t-1e-8).all()
    assert np.max(c[loc]-c)<=cap*s+1e-7
    return loc

def check():
    r=np.random.default_rng(121)
    for _ in range(180):
        t=np.sort(r.integers(0,50,size=9))
        d=int(r.integers(1,17));s=int(r.integers(1,13))
        c=finish(t,s)
        assert np.array_equal(assign(t,c,s,d,0),np.arange(len(t)))
        w=assign(t,c,s,d,100)
        hits=(c[w]-t<=d).sum()
        # Cardinality bipartite matching of arrival-to-slot feasibility.
        from scipy.sparse import csr_matrix
        from scipy.sparse.csgraph import maximum_bipartite_matching
        g=csr_matrix(((c[None,:]-s>=t[:,None])&(c[None,:]<=t[:,None]+d)).astype(int))
        assert (maximum_bipartite_matching(g,perm_type='column')>=0).sum()==hits
        assert hits<=max_accept(t,s,d)
        for k in [1,2,4,8]:assign(t,c,s,d,k)
    return True

def main(out):
    assert check()
    b=pd.read_csv(out/'hma_network.csv')
    params=pd.read_csv(out/'hma_sources.csv')
    t=clocks();rows=[]
    for g in b.query("fmt=='BFP8_tile' and size>4").itertuples():
        s=g.N*8e-9/5
        r=g.lowest_passing_split_only
        d=params[params['size']==g.size].ttft_s.item()
        for rep,y in enumerate(t/r):
            c=finish(y,s)
            a=c-y
            count=round(len(a)*.9)
            upper=max_accept(y,s,d)
            for cap in [0,1,2,4,8,16,32,64,128,256,999999]:
                z=assign(y,c,s,d,cap)
                b=c[z]-y
                assert abs(a.mean()-b.mean())<1e-7
                hit=(b<=d+1e-8).sum()
                assert hit<=upper
                later=b>a+1e-7;worse=(b>d)&(a<=d)
                gain=(b<=d)&(a>d)
                assert gain.sum()-worse.sum()==hit-(a<=d).sum()
                rec=dict(size=g.size,rps=r,packet=s,limit=d,rep=rep,n=len(y),cap=cap,delivered=len(y),
                         elapsed=c[-1]-y[0],link_rps=len(y)/(c[-1]-y[0]),mean=b.mean(),attain=hit/len(b),
                         possible=upper/len(y),promoted=gain.sum(),demoted=worse.sum(),paid=later.sum(),
                         paid_s=(b-a).max(),max_wait=b.max(),slow2=(b>2*d).mean(),slow5=(b>5*d).mean())
                for pc in [50,90,95,99,99.9]:rec['p'+str(pc)]=np.quantile(b,pc/100)
                rows.append(rec)
    write(rows,out,'hma_order_runs')
    x=pd.DataFrame(rows);agg=x.groupby(['size','cap']).mean(numeric_only=True).drop(columns=['rep']).reset_index()
    write(agg,out,'hma_order')
    print(agg[['size','cap','link_rps','mean','attain','p90','p99','p99.9','paid_s','demoted','paid','slow5']].round(4).to_string(index=False))
if __name__=='__main__':main(Path(sys.argv[1]))
