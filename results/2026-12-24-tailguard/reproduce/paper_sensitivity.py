"""Second test of the illustrative PrfaaS capacity exercise.

This explicitly adds a hypothesis that mixed demands are a convex average of class
means. The paper uses service at a mean length; these need not coincide. A second risk
is the integer granularity of whole-node role assignments. Test both.
"""
import itertools,sys
from pathlib import Path
import numpy as np,pandas as pd
from scipy.optimize import linprog
from scipy.special import ndtr
from audit import write
from paper_capacity import Rates,resources

def expanded(a,g,scale,wan=True,goal=None,ratio=.4,miscost=1.):
    p=a.long
    ps=3/a.near_short;pl=4/a.far_long
    # row 0=near, row 1=far. Only hidden cells change across miscost sensitivity runs.
    prices=np.array([[ps,(9/a.near_mixed-(1-p)*ps)/p*miscost],
             [(4/a.far_mixed-p*pl)/(1-p)*miscost,pl]])
    assert np.min(prices)>0
    decode=np.array([1/a.near_decode,1/(a.near_decode*g)])
    # Eight combinations: 2 sizes x 2 P sites x 2 D sites. Bidirectional when allowed.
    names=list(itertools.product(range(2),repeat=3))
    M=np.zeros((5,8))
    for k,(b,x,y) in enumerate(names):
        M[x*2,k]=prices[x,b]
        M[y*2+1,k]=decode[y]
        if x!=y:M[4,k]=a.gbps/a.target/p*(1 if b else ratio)
    c=M[4] if goal else -np.ones(8)
    eq=[[p if b==0 else p-1 for b,x,y in names]];rhs=[0.]
    if goal:eq.append([1.]*8);rhs.append(goal)
    success=None
    for i,j,A,V in resources(M,scale):
        bd=[(0,None if (wan or x==y) else 0) for b,x,y in names]
        w=linprog(c,A_ub=A,b_ub=V,A_eq=eq,b_eq=rhs,bounds=bd,method='highs')
        if w.success and sum(w.x)>1e-8 and (success is None or w.fun<success['obj']-1e-8):
            assert abs(w.x[:4].sum()/sum(w.x)-(1-p))<1e-7
            success=dict(obj=w.fun,near_P=i,far_P=j,rate=sum(w.x),bw=M[4]@w.x,
                        **{('long_' if b else 'short_')+'NF'[x]+'NF'[y]:v for (b,x,y),v in zip(names,w.x)})
    return success

def main():
    out=Path(sys.argv[1]);a=Rates()
    known=pd.read_csv(out/'prfaas_scale.csv')
    rows=[]
    for scale,g in itertools.product([0,1],[.5,1.,1.5,2.,2.5]):
        for ms in ([.9,1.,1.1] if g==1.5 else [1.]):
            r0=expanded(a,g,scale,False,miscost=ms)
            r1=expanded(a,g,scale,True,miscost=ms)
            base=known[(known.d_speed==g)&(known.scale==scale)]
            if len(base) and ms==1:
                assert r0['rate']>=base.zero.iloc[0]-1e-6 and r1['rate']>=base.best.iloc[0]-1e-6
            for scale_price in ([.2,.4,1.] if g==1.5 and ms==1. else [.4]):
                for label,t in [('paper',3.24),('p95',3.24*.95),('best',r1['rate']),
                   ('m95',r1['rate']*.95),('m90',r1['rate']*.9),('near',3.08),('plus',3.081)]:
                    x=expanded(a,g,scale,True,t,scale_price,ms)
                    rows.append(dict(scale=scale,g=g,cost=ms,price=scale_price,baseline=r0['rate'],
                                best=r1['rate'],test=label,target=t,feasible=x is not None,**(x or {})))
    write(rows,out,'prfaas_expanded')
    # Truncated Lognormal: distinct interpretations of K are left explicit. Eq. (3) uses
    # T at the mean length. The stated p and mean are rounded at a grid threshold.
    pieces=[]
    for K in (1000,1024):
        c=np.array([128.,19.4*K,128*K])
        y=np.log(c)-9.9
        norm=ndtr(y[-1])-ndtr(y[0])
        for i,j,label in [(0,2,'all'),(0,1,'short'),(1,2,'long')]:
            u=ndtr(y[j])-ndtr(y[i])
            avg=np.exp(9.9+.5)*(ndtr(y[j]-1)-ndtr(y[i]-1))/u
            size=np.interp(avg/K,[1,8,32,128],[190.8,308.9,701.3,2316.3])
            time=np.interp(avg/K,[1,8,32,128],[.44,.72,1.84,7.4])
            pieces.append(dict(K=K,part=label,prob=u/norm,mean=avg,size_MiB=size,
                          sec_interp=time,gbps_interp=size*(2**20)*8*3.24*(u/norm)/1.e9))
    write(pieces,out,'prfaas_dist')
    print(pd.DataFrame(pieces).round(5).to_string(index=False))
if __name__=='__main__':main()