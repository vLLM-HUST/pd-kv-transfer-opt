"""Smooth-stream vs average-only headstart workload; never assume actual SLOs.
The ideal helping side may emit the initial forced P output for free. For a
fixed workload, the main side cannot serve a token before r, then may be magic.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import math,sys
from stream import demand
from audit import write,STATE
def mean_charge(R,T,dt,L,b):
    end=T+dt*(L-1)
    if b:
        # Start at r (or when the first token must have been sent, if r<=T);
        # as b<=dt, r<=T always permits the whole output on MD.
        return np.minimum(L,np.maximum(0,L-1-np.floor_divide(end-R,b)))
    return np.where(R>end,L,0)
def test():
    for T in range(-3,7):
        for R in range(40):
            for dt in [2,5,10]:
                for L in [2,4,5,6,20]:
                    for b in [0,1,2]:
                        m=mean_charge(R,T,dt,L,b)
                        assert m==min(i for i in range(L+1) if i==L or R+(L-1-i)*b<=T+dt*(L-1))
def metrics(y,k,b):
    L=y.L.to_numpy()
    assert (k<=L).all() and (k>=0).all()
    full=np.maximum(k-1,0)
    n=len(y);low=y.low.to_numpy();l=low.sum();t=math.ceil(.9*n);o=L.sum()
    return dict(n=n,output=o,need30=np.sort(full)[:l].sum(),n30=l,low30=full[low].sum(),low30_pct=100*full[low].sum()/o,
          low30_done=(k[low]==L[low]).sum(),low30_all=L[low].sum(),
          need90=np.sort(full)[:t].sum(),p90cost=100*np.sort(full)[:t].sum()/o,
          pct30=100*np.sort(full)[:l].sum()/o,pct_all=100*full.sum()/o,all_finish=(k==L).sum(),
          attainable_062=int((np.sort(full).cumsum()<=math.floor(o*.062)).sum()))
def main():
    out=Path(sys.argv[1]);test()
    x=pd.read_csv(out/'stream_jobs.csv')
    plan=pd.read_csv(out/'plan.csv').set_index('id')
    tables=[]
    for (s,a),y in x.groupby(['series','arm']):
        speed=1 if a=='B' else 5
        p=y.p.to_numpy();L=y.L.to_numpy();wire=y.wire.to_numpy();exact=plan.loc[y.id].exact.to_numpy()
        for tag,delta in [
                ('recorded',y.ready.to_numpy()-p),('first_step_on_wire',y.d.to_numpy()-p),
                ('private_wire',np.ceil(wire*8/speed)),
                ('private_exact',np.ceil((STATE+20480*exact)*8/speed)),
                ('state_only',np.repeat(math.ceil(STATE*8/speed),len(y))),
                ('half',np.ceil((y.ready.to_numpy()-p)*.5)),
                ('quarter',np.ceil((y.ready.to_numpy()-p)*.25))]:
            r=p+delta.astype(np.int64)
            for t in [20,30,50,100,250]:
                for rule,b in [('paced',0),('average',0),('average',10),('average',20)]:
                    h=int(t*1e6)
                    k=demand(r,p,h,L) if rule=='paced' else mean_charge(r,p,h,L,b*1000000)
                    if b==0 and rule=='average':assert np.all(k<=demand(r,p,h,L))
                    tables.append(dict(series=s,arm=a,clock=tag,rule=rule,mean_main_ms=b,gap_ms=t,**metrics(y,k,b)))
    f=pd.DataFrame(tables)
    write(f,out,'stream_cases')
    print(f.query('series=="pilot" & arm=="B" & gap_ms==50 & (rule=="paced" or (clock in ["recorded","private_wire","private_exact"]))')[['clock','rule','mean_main_ms','need30','low30','low30_pct','low30_done','need90','p90cost','pct30','pct_all','attainable_062']].round(2).to_string(index=False))
if __name__=='__main__':main()