"""Streaming diagnostics for PDD. No device access; never turn these proxies into measured results.
The real client sees only D output. The artificial early-head trace only substitutes
a timestamp. It does NOT model equivalence of sampling or a working handoff.
"""
from pathlib import Path
import sys,math
from itertools import combinations
import numpy as np
import pandas as pd
from audit import write,rows
NS=10**9
def clients(root,q):
    ret=[]
    for (s,a),g in q.groupby(['series','arm']):
        f=(root if s=='pilot' else root/'diagnosis')/a/'client.jsonl.gz'
        m={r['id']:r for r in rows(f) if 'start' in r and r.get('state')=='done'}
        low=set(g.sort_values(['p_ratio','start_s','id']).head(int(len(g)*.3)).id)
        for r in g.itertuples():
            c=m[r.id];times=np.array(c['tokens'],dtype=np.int64)-c['start']
            p=c['p_end']-c['start'];W=len(times)
            assert 1<W==r.output
            assert 0<=p<times[0] and np.all(np.diff(times)>=0)
            assert abs(p*1e-9-r.p_s)<1e-6 and abs(times[0]*1e-9-r.ttft_s)<1e-6
            row=dict(series=s,arm=a,id=r.id,low=r.id in low,L=W,p=p,d=times[0],
                ready=p+round(r.relay_interval_s*1e9),wire=r.wire_B,hit=r.p_ratio)
            assert p<row['ready']<=times[0]+10000
            for k,u in [('orig',times),('early',np.r_[p,times[1:]])]:
                delta=np.diff(u)/1e6
                row.update({k+'_'+h:v for h,v in dict(ttft=u[0]/1e9,tpot=delta.mean(),maxgap=delta.max(),
                    secondgap=delta[0],stall_100=(delta>100).sum(),stall_500=(delta>500).sum(),
                    stall_1000=(delta>1000).sum()).items()})
                if k=='orig':assert abs(delta.mean()-r.tpot_ms)<1e-5
            ret.append(row)
    return pd.DataFrame(ret)
def view(q,scenario):
    y=q.copy()
    mask=q.low if scenario=='low30' else np.repeat(scenario=='all',len(q))
    r=dict(mode=scenario,n=len(q),early=sum(mask),output=q.L.sum())
    for col in ['ttft','tpot','secondgap','maxgap']:
        y[col]=np.where(mask,q['early_'+col],q['orig_'+col])
        for pc in [50,90,99]:
            r[col+str(pc)]=y[col].quantile(pc/100)
    for v in [100,500,1000]:
        r['stall_req_'+str(v)]=int((y.maxgap>v).sum())
        r['stall_cnt_'+str(v)]=int(np.where(mask,q['early_stall_'+str(v)],q['orig_stall_'+str(v)]).sum())
        r['stall_while_mean50_'+str(v)]=int(((y.tpot<=50)&(y.maxgap>v)).sum())
    r['head30']=(y.ttft<=30).sum();r['mean50']=(y.tpot<=50).sum()
    return r
def demand(ready,deadline,period,L):
    # count strictly earlier service deadlines than earliest possible MD output
    return np.minimum(L,np.maximum(0,(ready-deadline+period-1)//period))
def test():
    for T in range(-3,7):
        for R in range(40):
            for delta in [1,2,5,10]:
                for L in [1,2,4,5,6,20]:
                    k=demand(R,T,delta,L)
                    assert k==sum(T+i*delta<R for i in range(L))
    for k in range(8):
        d=[4,0,4,2,1,0,1]
        assert sum(sorted(d)[:k])==min(sum(z) for z in combinations(d,k))
def bounds(y):
    # RLD service must cover each deadline before MD could first generate.
    # Choose the cheapest feasible subset; neither availability nor handoff costs are modeled.
    L=y.L.to_numpy();p=y.p.to_numpy();n=len(y);c=math.ceil(n*.9)
    o=int(L.sum())
    for when in ['ready','d']:
        r=y[when].to_numpy()
        for gap_ms in [20,30,50,100,250,500]:
            for ref,x in [('p',a) for a in [0,.25,.5,1,2,5,10]]+[('start',a) for a in [10,20,30,40,45,50,55,60,65,70]]:
                t=(p if ref=='p' else np.zeros(n,np.int64))+round(x*NS)
                eligible=p<=t
                work=demand(r,t,gap_ms*10**6,L)
                forced=(work==L)&eligible
                for init in [0,1]:
                    charge=np.maximum(0,work-init)
                    seq=np.sort(charge[eligible])
                    need=seq[:c].sum() if len(seq)>=c else -1
                    yield dict(ref=ref,limit=x,main=when,period=gap_ms,freefirst=init,n=n,
                         all_output=o,target=c,eligible=eligible.sum(),already=sum(eligible&(charge==0)),
                         work90=need,share90=need/o if need>=0 else np.nan,
                         work_all_eligible=seq.sum(),share_eligible=seq.sum()/o,
                         local_only=forced.sum(),local_output=L[forced].sum(),
                         total_low30=charge[y.low&eligible].sum(),low_output=L[y.low&eligible].sum(),
                         would_finish_low=(forced&y.low).sum(),
                         low_n=sum(y.low&eligible),
                         attainable_062=sum(seq.cumsum()<=math.floor(o*.062)),attainable_1=sum(seq.cumsum()<=math.floor(o*.1)))
def main():
    root,out=map(Path,sys.argv[1:3]);test()
    q=pd.read_csv(out/'joined.csv')
    x=clients(root,q)
    assert len(x)==816
    write(x,out,'stream_jobs')
    summary=[];b=[]
    for (s,a),y in x.groupby(['series','arm']):
        for u in ['original','low30','all']:
            summary.append(dict(series=s,arm=a,**view(y,u)))
        for z in bounds(y):b.append(dict(series=s,arm=a,**z))
    write(summary,out,'stream_retime');write(b,out,'stream_min')
    print(pd.DataFrame(summary).query("series=='pilot'")[['arm','mode','ttft90','tpot90','secondgap90','maxgap90','stall_req_1000','mean50','stall_while_mean50_1000']].round(3).to_string(index=False))
    print(pd.DataFrame(b).query("series=='pilot' & period==50 & main=='ready' & freefirst==1 & ((ref=='p' & limit in [0,1,5]) | (ref=='start' & limit in [10,50,55,60]))")[['arm','ref','limit','n','target','eligible','already','share90','share_eligible','local_only','attainable_062']].round(3).to_string(index=False))
if __name__=='__main__':main()