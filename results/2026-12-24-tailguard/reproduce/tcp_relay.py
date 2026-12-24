"""A service requirement check on external D2 timings, not a PDD implementation.
Assume a common minimum payload PER cutover, an aggregate fluid envelope with
a one-time burst allowance per interval, instant P, instant MD catch-up, free
first item. Each source-only completion costs the other 511 outputs. See Ch.20.
All times in seconds. Attribution: Sunghyun Jun, Chunk First, data CC BY 4.0.
"""
import numpy as np, pandas as pd
from pathlib import Path
import sys, itertools
from tcp_bandwidth import load_fixed, fifo, write, UNIT, N, O, BWS

def segments(r,p):
    e=fifo(r,p)
    b=np.flatnonzero(e[:-1]<r[1:])+1
    return np.split(np.arange(len(r),dtype=int),b)

def table(r,p,b):
    # For S, even ignoring all other jobs, completion of all S must be >=
    # M(S) = max_{i in S} { r_i + |{j in S:r_j>=r_i}|*p } - b.
    # r sorted, the earlier tied release gives the strongest bound.
    n=len(r)
    assert (np.diff(r)>=0).all() and n<=20 and 0<=b<p
    items=1<<n
    count=np.zeros(items,dtype=np.int16)
    m=np.full(items,-np.inf)
    for i in reversed(range(n)):
        step=1<<i
        old=slice(0,items,2*step);new=slice(step,items,2*step)
        count[new]=count[old]+1
        m[new]=np.maximum(m[old],r[i]+count[new].astype(float)*p-b)
    assert count[-1]==n and abs(m[-1]-fifo(r,p,b)[-1])<1e-9
    pop=[np.flatnonzero(count==k) for k in range(n+1)]
    edges=[]
    for cur in pop[1:]:
        for i in range(n):
            q=cur[(cur&(1<<i))!=0]
            if len(q):edges.append((i,q))
    return m,pop,edges

def lower(tab,d):
    # Choose k streams freely. Only count compulsory relay items before MD can take over.
    m,pop,edges=tab
    vals=np.full(len(m),10**7,dtype=np.int32);vals[0]=0
    for i,q in edges:
        v=vals[q^(1<<i)]+np.searchsorted(d[i],m[q]-1e-10,side='left')
        vals[q]=np.minimum(vals[q],v)
    return np.array([vals[ids].min() for ids in pop])

def combine(a,b):
    # Minimum over all requests protected across independent segments.
    z=np.full(len(a)+len(b)-1,10**7,dtype=int)
    for i,u in enumerate(a):
        z[i:i+len(b)]=np.minimum(z[i:i+len(b)],u+b)
    return z

def scenario(r,targets,p,b=.01,details=None):
    assert (np.diff(r)>=0).all()
    groups=segments(r,p)
    ans={k:np.array([0]) for k in targets}
    for g in groups:
        tab=table(r[g],p,b)
        for tag,d in targets.items():
            v=lower(tab,d[g])
            ans[tag]=combine(ans[tag],v)
            if details is not None:
                details.append(dict(goal=tag,first0=g[0],last0=g[-1],jobs=len(g),min_all=v[-1],
                   min_except_one=v[-2],release_first_s=r[g[0]],release_last_s=r[g[-1]],all_earliest_s=tab[0][-1]))
    return ans

def evaluate(r,d,p,b,ans):
    # Even if some protected streams stay entirely in the source domain,
    # each one must pay d.shape[1]. A separate min across counts permits that choice.
    n=len(r)
    def cost(z):return ((z[:,None]-1e-10)>d).sum(axis=1)
    simple=cost(r+p-b)
    fifo_v=cost(fifo(r,p,b))
    all_src=d.shape[1]
    assert np.all(np.diff(ans)>=0) and ans[-1]<=fifo_v.sum() and (simple<=fifo_v).all()
    best=np.minimum.accumulate(ans-all_src*np.arange(n+1))+all_src*np.arange(n+1)
    assert np.array_equal(best,ans)
    assert (ans>=np.r_[0,np.sort(simple).cumsum()]).all()
    return dict(min_self=simple.sum(),min_queue=ans[-1]-simple.sum(),all_arrival_order=fifo_v.sum(),
        need_if_alone=sum(simple>0),need_fifo=sum(fifo_v>0),
        max_k_at_six_point_two=int(np.flatnonzero(best<=N*O*.062)[-1]),
        k100=int(best[-1]),k99=int(best[99]),k95=int(best[95]),k90=int(best[90]),k75=int(best[75]),
        k50=int(best[50]),all_pct=100*best[-1]/(N*O),pct90=100*best[90]/(N*O))

def main(src,out):
    rec=load_fixed(src,out)
    r=rec[5]['rel']
    f=rec[5]['abs'][:,0]
    each=rec[5]['abs'][:,1:]
    rows=[];curves=[];breaks=[]
    freeze=[]
    for g in BWS:
        u=rec[g]['tt']+r
        freeze.append(dict(gbps=g,origin='observed_first',due_earlier=(u[:,None]>each+1e-10).sum(),
              requests_any=(u>each[:,0]).sum(),requests_whole=(u>each[:,-1]).sum()))
    # Deadlines specify latest acceptable delivery times, not required minimum speed.
    # Each is relative to the same 5-Gbps release. First delivery is free.
    for size,g in [(UNIT,g) for g in (1,2,3,5)]+[(s,1) for s in (140000000,120000000,106330000,100000000,80000000,UNIT//2)]:
        p=size*8e-9/g
        b=.01
        targets={'every':each,'same_finish':np.repeat(each[:,-1,None],O-1,axis=1)}
        if size==UNIT and g==1:
            for ml in (50,100,250,500,1000,2000):targets['slack%d'%ml]=each+ml*1e-3
            for ml in (15,20,30,50):targets['gap%d'%ml]=f[:,None]+np.arange(1,O)*ml*1e-3
            for ml in (500,1000,3000):targets['first%d_gap50'%ml]=r[:,None]+ml*1e-3+np.arange(1,O)*.05
        ans=scenario(r,targets,p,b,breaks if g==1 and size==UNIT else None)
        for tag,d in targets.items():
            res=evaluate(r,d,p,b,ans[tag])
            rows.append(dict(bytes_assumed=size,gbps=g,burst_s=b,goal=tag,**res))
            curves.extend(dict(bytes_assumed=size,gbps=g,burst_s=b,goal=tag,k=i,lower=v) for i,v in enumerate(ans[tag]))
        if size==UNIT and g==1:
            for b0 in (0.,.1):
                x=scenario(r,{'every':each},p,b0)['every']
                rows.append(dict(bytes_assumed=size,gbps=g,burst_s=b0,goal='every',**evaluate(r,each,p,b0,x)))
    z=pd.DataFrame(rows)
    print(z[['bytes_assumed','gbps','burst_s','goal','min_self','k100','k99','k95','k90','all_arrival_order','max_k_at_six_point_two']].to_string(index=False))
    print(pd.DataFrame(freeze).to_string(index=False))
    write(z,out,'tcp_relay');write(curves,out,'tcp_relay_k');write(freeze,out,'tcp_relay_freeze');write(breaks,out,'tcp_relay_segments')
if __name__=='__main__':main(*map(Path,sys.argv[1:3]))
