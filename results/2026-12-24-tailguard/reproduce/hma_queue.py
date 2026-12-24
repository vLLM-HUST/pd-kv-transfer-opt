"""Equal-size, equal-relative-deadline single-link capacity experiment.
Hypothetical Poisson arrivals at the visible HMA rates. Not the authors' clock.
Greedy cardinality is verified on small equal-size queue instances by subset search.
No decoding rate, quality constraint, finite hardware, propagation or queue at endpoints.
"""
import itertools,sys,math
from pathlib import Path
import numpy as np
import pandas as pd
from audit import write

def max_accept(times,p,limit):
    end=-math.inf;ok=0
    for t in times:
        cand=max(t,end)+p
        if cand<=t+limit:
            ok+=1
            end=cand
    return ok

def direct(times,p,limit):
    # Any retained sequence works in release order when all p and relative deadlines agree.
    # Exact test by processor-demand criterion on every interval of retained tasks.
    for n in range(len(times),0,-1):
        for u in itertools.combinations(times,n):
            if all(p*(j-i+1)<=u[j]+limit-u[i] for j in range(n) for i in range(j+1)):return n
    return 0

def tests():
    rng=np.random.default_rng(78199)
    for _ in range(210):
        t=sorted(rng.integers(0,40,size=9).tolist())
        p=int(rng.integers(1,15));d=int(rng.integers(1,17))
        assert direct(t,p,d)==max_accept(t,p,d)
        assert len(t)-max_accept(t,p,d)==len(t)-max_accept([a+3 for a in t],p,d)
    # Analytical special cases. Identical interarrival T >= p attains all,
    # with Poisson arrivals and no waiting (d=p), long-run throughput r/(1+r*p).
    assert max_accept(range(10),1,1)==10 and max_accept(range(10),2,2)==5
    t=np.cumsum(rng.exponential(size=100000))
    assert abs(max_accept(t,1.,1.)/len(t)-.5)<.005
    return True

def wait_cdf(x,p,r):
    # M/D/1 stationary CDF P[W <= x]; no discards, FCFS only.
    if x<0:return 0.
    rho=p*r
    if rho>=1:return np.nan
    def term(k):
        z=r*(x-k*p)
        return (-z)**k*math.exp(z)/math.factorial(k)
    assert x/p<20
    return (1-rho)*math.fsum(term(k) for k in range(1+math.floor(x/p)))

def clocks():
    m=8;n=50000
    t=np.random.default_rng(20261223).exponential(size=(m,n)).cumsum(axis=1)
    return t

def cutrun(t,period,limit):
    m,n=t.shape
    pos=np.arange(n)*period
    waiting=np.maximum.accumulate(t-pos,axis=1)+pos-t
    assert waiting.min()>=-1e-8
    native=(waiting+period<=limit).mean(axis=1)
    if period>limit:
        upper=np.zeros(m)
    else:
        upper=np.array([max_accept(z,period,limit) for z in t])/n
    assert (native<=upper+1e-9).all()
    return dict(FCFS_mean=native.mean(),FCFS_min=native.min(),FCFS_max=native.max(),best_mean=upper.mean(),best_min=upper.min(),best_max=upper.max())

def main(out):
    assert tests()
    q=pd.read_csv(out/'hma_network.csv')
    u=pd.read_csv(out/'hma_sources.csv')
    r=clocks()
    records=[]
    for g in q.query('fmt=="BFP8_tile"').itertuples():
        meta=u[u['size']==g.size].iloc[0];T=meta.ttft_s
        for rate_case,rate in [('first_gap',g.lowest_passing_split_only),('paper',g.ref_rps)]:
            t=r/rate
            for bw in [1.,5.,10.,20.]:
                p=g.N*8e-9/bw
                for frac in ([0,.25,.5,.75] if bw==5 else [0]):
                    budget=T*(1-frac)
                    m=cutrun(t,p,budget)
                    cdf=wait_cdf(budget-p,p,rate) if budget/p<19 else np.nan
                    if not np.isnan(cdf):
                        assert abs(m['FCFS_mean']-cdf)<.02,(g.size,rate,bw,p,budget,cdf,m)
                    records.append(dict(size=g.size,case=rate_case,rate=rate,bw=bw,s=p,load=rate*p,first=T,
                            blocked_fraction=frac,deadline=budget,reserved=T-budget,stationary_FCFS=cdf,**m))
    write(records,out,'hma_poisson')
    x=pd.DataFrame(records).query('bw==5 & case=="first_gap"')
    print(x[['size','rate','load','deadline','stationary_FCFS','FCFS_mean','best_mean','best_min','best_max']].round(4).to_string(index=False))
if __name__=='__main__':main(Path(sys.argv[1]))
