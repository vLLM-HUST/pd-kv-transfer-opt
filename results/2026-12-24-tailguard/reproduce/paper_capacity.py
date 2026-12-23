"""Counterfactual comparisons under the published PrfaaS v2 and PDD v1 numbers.
No machine claims. Units are nodes of 8 accelerators. No speed is inferred for an
unobserved device/phase. Mix recipes keep their original ratio of short and long.
"""
import sys,itertools,math
from pathlib import Path
from dataclasses import dataclass
import numpy as np
from scipy.optimize import linprog
import pandas as pd
from audit import write

@dataclass(frozen=True)
class Rates:
    long:float=.496
    # Measured-profile-model outputs from table 6, per collection of nodes
    near_mixed:float=2.11   # 9 P nodes
    near_short:float=1.64   # 3 P nodes
    far_mixed:float=2.45    # 4 P nodes
    far_long:float=1.61     # 4 P nodes
    near_decode:float=6.25/8 # smallest of 6.25/8, 2.35/3, 3.91/5
    target:float=3.24
    gbps:float=13.
    def change(self,**opts):return Rates(**(self.__dict__|opts))

def pr_A(a,q):
    # Four recipes: near full mix, far full mix, near shorts + far longs all served
    # at their own sites, same input split with long requests decoded near.
    # q is per-node throughput of remote decoding at equivalent output length and SLO.
    p=a.long
    return np.array([[9/a.near_mixed,0.,(1-p)*3/a.near_short,(1-p)*3/a.near_short],
                   [1/a.near_decode,0.,(1-p)/a.near_decode,1/a.near_decode],
                   [0.,4/a.far_mixed,p*4/a.far_long,p*4/a.far_long],
                   [0.,1/q,p/q,0.],
                   [0.,0.,0.,a.gbps/a.target]])

# Enumerate every possible integer P/D instance split. Relaxed time sharing is an additional case.
def resources(A,integer):
    if integer:
        k=int(integer)
        # Replicate both sites k-fold, report per base layout. Rate mixtures are continuous.
        for i,j in itertools.product(range(8*k+1),range(4*k+1)):
            yield i/k,j/k,A[:4,:],np.array([i/k,8-i/k,j/k,4-j/k],float)
    else:
        yield -1,-1,np.array([A[0]+A[1],A[2]+A[3]]),np.array([8.,4.])

def solve(a,q,integer=False,wan=False,demand=None):
    A=pr_A(a,q)
    obj=np.array([0.,0.,0.,-1.]) if demand else np.ones(4)
    best=-math.inf;bestz=None;zargs=None
    for i,j,U,V in resources(A,integer):
        bnd=[(0.,None)]*3+[(0.,None if wan else 0.)]
        cons={} if demand is None else dict(A_eq=np.ones((1,4)),b_eq=[demand])
        sol=linprog(-obj,A_ub=U,b_ub=V,bounds=bnd,**cons,method='highs')
        if sol.success and -sol.fun>best+1.e-9:
            best=-sol.fun
            z=sol.x
            assert (U@z<=V+1e-6).all() and min(z)>-1e-6
            if not wan:assert abs(z[3])<1e-8
            bestz=z;zargs=(i,j)
    if bestz is None:return None
    i,j=zargs;x,y,u,v=bestz
    w=A@bestz
    return dict(near_P=i,far_P=j,near_mix=x,far_mix=y,split_whole=u,split_cross=v,
            rate=sum(bestz),near_p_w=w[0],near_d_w=w[1],far_p_w=w[2],far_d_w=w[3],
            egress_Gbps=w[4],remote_D=(y+a.long*u),remote_P=y+a.long*(u+v))

def closed(a,q):
    # Independent check of the zero-WAN time-sharing answer. A mixture of at most two
    # whole-recipes suffices at a vertex.
    A=pr_A(a,q)
    M=np.array([A[0,:3]+A[1,:3],A[2,:3]+A[3,:3]])
    cap=np.array([8.,4.])
    best=0.
    for i in range(3):
        best=max(best,min(cap[k]/M[k,i] for k in range(2) if M[k,i]>0))
    for i,j in itertools.combinations(range(3),2):
        b=M[:,[i,j]]
        if abs(np.linalg.det(b))<1e-10:continue
        v=np.linalg.solve(b,cap)
        if min(v)>-1e-8:best=max(best,v.sum())
    return best

def breakpoint(a,rate,integer=False):
    # For any fixed target, value of maximizing residual far-node capacity per
    # far output determines the best possible rate. Instead use a scalar bisection on full LP.
    def feasible(q):
        if not integer:return closed(a,q)>=rate-1e-9
        return solve(a,q,integer,False)['rate']>=rate-1e-9
    lo=1e-4;hi=1000.
    if not feasible(hi):return None
    for _ in range(30):
        mid=(lo+hi)/2
        if feasible(mid):hi=mid
        else:lo=mid
    return hi

def pdd(out):
    # Reported total cost, plus an alternative two-line billing assumption. This is
    # NOT a correction: a single circuit or duplex billing may already cover both directions.
    a=[]
    for price,lines in itertools.product([1.2,1.25,1.3],[0,1,2]):
        h=43+32*price+.35*lines
        row=dict(premium=price,lines=lines,nodes_paid=h,BCR=11.5/h,ratio=(11.5/h)/(9/88),
                 hardware_share=(88/h),rps_factor=11.5/9)
        a.append(row)
    write(a,out,'pdd_cost')
    a=[]
    for r in [3.,3.5,3.9375,4.,9*43/88,4.5,5.,5.5,6.]:
        for price in [1.2,1.3]:
            need=11.5-r
            price_target=11.5*(43+32*price)/(43+32*price+.35)
            a.append(dict(h100_rate=r,price=price,h200_needed=need,per_node=need/32,
                          vs_9_per_88=(need/32)/(9./88),cheaper_needs=price_target-r))
    write(a,out,'pdd_threshold')

def main():
    out=Path(sys.argv[1]);pdd(out)
    a=Rates();tables=[];demands=[];thresholds=[]
    for modes in [False,True]:
        for fac in [.25,.5,.75,1.,1.25,1.5,1.75,2.,2.5,3.,4.]:
            q=fac*a.near_decode
            for wan in [False,True]:
                r=solve(a,q,modes,wan)
                if not (modes or wan):assert abs(r['rate']-closed(a,q))<1e-6
                if wan:assert r['rate']>=a.target-.001
                tables.append(dict(d_speed=fac,q=q,integer=modes,wan=wan,**r))
            for drop in [0.,.02,.05,.10,.15]:
                t=a.target*(1-drop)
                r=solve(a,q,modes,True,t)
                assert r is not None and r['egress_Gbps']<a.gbps+.01
                demands.append(dict(d_speed=fac,q=q,integer=modes,loss=drop,**r))
        for drop in [0.,.02,.05,.10,.15]:
            t=a.target*(1-drop)
            q=breakpoint(a,t,modes)
            row=solve(a,q,modes,False) if q else {}
            thresholds.append(dict(test='main',integer=modes,loss=drop,q=q,
                                   d_speed=q/a.near_decode if q else None,**row))
        print(pd.DataFrame(tables).query('integer==@modes and wan==False').round(4).to_string(index=False),flush=True)
    alt=[]
    for scale in [1,2,4,0]:
        for fac in [.5,1.,1.5,2.]:
            q=fac*a.near_decode
            r0=solve(a,q,scale,False);r1=solve(a,q,scale,True)
            for loss in [0.,.02,.05,.1]:
                target=r1['rate']*(1-loss)
                r=solve(a,q,scale,True,target)
                assert r and r['rate']>0 and r['egress_Gbps']<=r1['egress_Gbps']+.01
                alt.append(dict(scale=scale,loss=loss,d_speed=fac,zero=r0['rate'],best=r1['rate'],
                        gap=(r1['rate']/r0['rate']-1),**r))
    write(alt,out,'prfaas_scale')
    # Sensitivity to two-decimal input figures and recipe costs. Not statistical error estimates.
    for test,r in [('near_fast',a.change(near_decode=2.35/3)),('near_mid',a.change(near_decode=3.91/5)),
                   ('cost_plus_5pct',a.change(near_mixed=a.near_mixed/1.05,near_short=a.near_short/1.05,
                          far_long=a.far_long/1.05,far_mixed=a.far_mixed/1.05)),
                   ('cost_minus_5pct',a.change(near_mixed=a.near_mixed/.95,near_short=a.near_short/.95,
                          far_long=a.far_long/.95,far_mixed=a.far_mixed/.95))]:
        q=breakpoint(r,r.target)
        row=solve(r,q,False,False) if q else {}
        thresholds.append(dict(test=test,integer=False,loss=0.,q=q,d_speed=q/r.near_decode if q else None,**row))
    print(pd.DataFrame(thresholds).round(4).to_string(index=False))
    write(tables,out,'prfaas_rates');write(thresholds,out,'prfaas_threshold');write(demands,out,'prfaas_required')
if __name__=='__main__':main()