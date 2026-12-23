"""Ideal preemptive D->P link with layer deadlines; fixed successful client clocks.
Releases at original client submit. Each group's deadline tracks its first use.
The maximum lateness under EDF is the smallest extra constant lead required over all requests.
This is not a measured queue or an endogenous return trajectory.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import sys
from audit import write,STATE
from placement import BYTE
from pressure import edf

def schedule(y,group,rate,chunk,bw,clock):
    rel=y.start.to_numpy()
    if clock=='submit':
        run=rel.copy()
    elif clock=='measured':
        run=y.p_first.to_numpy()
    elif clock=='conservative':
        run=y.p_first.to_numpy()-.1
    else:raise ValueError(clock)
    assert (run>=rel).all()
    i=np.arange(0,40,group)
    miss=y.p_lag.to_numpy(dtype=np.int64)
    prior=(i/40)[None,:]*(np.minimum(y.wd.to_numpy(),chunk)/rate)[:,None]
    ready=np.broadcast_to(rel[:,None],prior.shape).ravel()
    due=(run[:,None]+prior).ravel()
    cost=np.where(np.arange(40)%4==3,(BYTE//10)*miss[:,None],STATE//30).reshape(len(y),-1,group).sum(2)
    assert (cost.sum(1)==(STATE+BYTE*miss)).all()
    work=cost.ravel()/(bw*125e6)
    lead=edf(ready,due,work)
    # independent interval scan at unique request releases
    order=np.argsort(due,kind='stable')
    p=work[order];r=ready[order];d=due[order]
    req=np.repeat(y.id.to_numpy(),len(i))[order]
    maxval=-1e8;one=0
    for start in rel:
        match=(r>=start)
        demand=(p*match).cumsum()
        excess=np.where(match,demand-d+start,-np.inf)
        at=excess.argmax()
        if excess[at]>maxval:
            maxval=excess[at];ids=sorted(set(req[match&(d<=d[at])]))
            after=start;before=d[at];need=demand[at]
    assert abs(max(maxval,0)-lead)<1e-6
    if lead>0:assert edf(ready,due+lead,work)<1e-6
    alone=cost.cumsum(axis=1)/(bw*125e6)-prior-(run-rel)[:,None]
    return dict(lead_s=lead,slack_s=-maxval,max_alone_s=max(0,alone.max()),single_late=(alone.max(1)>1e-8).sum(),
           total_GB=cost.sum()/1e9,from_s=after,to_s=before,busy_s=need,ids='|'.join(ids),n_swaps=len(y),
           colliding=len(ids),min_wait=(run-rel).min(),median_wait=np.median(run-rel))
def main():
    out=Path(sys.argv[1])
    j=pd.read_csv(out/'job_events.csv')
    stages=pd.read_csv(out/'paths.csv')
    results=[]
    for k in [512,2048]:
        y=stages[(stages.name=='Short'+str(k))&(stages.finish=='off')&(stages.p_lag>0)]
        assert (y.ap==y.rp).all()
        for (s,a),w in j.groupby(['series','arm']):
            f=w.merge(y[['id','p_lag','wd']],on='id',validate='one_to_one')
            for g in [40,4,1]:
                for bw in [.25,.5,1,5]:
                    for time in ['submit','measured','conservative']:
                        for rate,chunk in [(4000,4096),(8000,4096),(4000,512)]:
                            if g==40 and (rate!=4000 or chunk!=4096):continue
                            v=schedule(f,g,rate,chunk,bw,time)
                            results.append(dict(series=s,arm=a,k=k,group=g,bw=bw,clock=time,rate=rate,chunk=chunk,**v))
    write(results,out,'pipe_windows')
    x=pd.DataFrame(results)
    print(x.query('series=="pilot" & k==2048 & bw==1 & rate==4000 & chunk==4096 & clock!="measured"')[['arm','clock','group','min_wait','lead_s','max_alone_s','slack_s','total_GB','colliding','ids']].round(4).to_string(index=False))
if __name__=='__main__':main()