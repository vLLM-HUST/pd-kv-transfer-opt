"""Profile first-chunk overlap on the frozen SWE chains; reduce FreeInference sensitivity.
Each mixed model has 30 linear-attention and 10 ordinary attention layers. We pay
for both recurrent state and any still-missing attention positions. This is ONLY
marginal, per-request cost before any change in queueing or successor arrivals.
"""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from audit import write,STATE
from placement import BYTE

def exposed(a,d,rate,bw,group=1,chunk=4096,queue=0,driver=0,layer_group_start=0,att_share=.25):
    # Independent chain simulation. Entries in ms; queue,driver are single offsets.
    a=np.asarray(a,dtype=float).reshape((-1,1));d=np.asarray(d,dtype=float).reshape((-1,1))
    is_full=(np.arange(40)%4==3)
    payload=np.where(is_full,a*BYTE/10,STATE/30)
    ops=np.minimum(d,chunk)*1000/rate*np.where(is_full,att_share/10,(1-att_share)/30)
    need=payload.reshape(len(d),40//group,group).sum(2)
    op=ops.reshape(len(d),40//group,group).sum(2)
    done=0.;copy=driver;run=queue
    for b,c in zip(need.T,op.T):
        copy=copy+layer_group_start+b/(125000*bw)
        run=np.maximum(run,copy)+c
    return np.maximum(0,run-queue-ops.sum(1))

def verify(z):
    # Separate check of the C++ timing through the independent unmirrored prefix ledger.
    import pyarrow.parquet as pq
    f=pq.read_table(z/'chain.parquet',columns=['primary','n','j','week','new','extra512','extra2048'],use_threads=False).to_pandas()
    f=f.loc[f.primary&(f.n>1)&(f.j>0)].copy()
    assert len(f)==1160587
    return f

def status(x):
    t=x.copy()
    t['prior']=t['pay_ms']/t.n
    t['reverse_TB']=(t['back_B']+t.fg_B)/1e12
    t['pull_TB']=t.fg_B/1e12
    t['near_free']=t.zero/t.positive.replace(0,np.nan)
    t['use']=t['take']/t.positive.replace(0,np.nan)
    t['pct']=1-t['repeat']/t.base.replace(0,np.nan)
    t['over1_pct']=100*t.gt1/t.n
    t['quota']=t['take']+t.starts
    return t

COLS='endpoints view bw k policy t att_t rate rule group chunk queue driver layer_group_start att_share'.split()
NAMES='group chunk queue driver layer_group_start att_share'.split()
def ext(t,cache,out):
    if cache is None:return
    z=verify(cache)
    check=[]
    for k in [512,2048]:
        u=z[z['extra'+str(k)]>0]
        g=u['extra'+str(k)].to_numpy(dtype=np.int64)
        d=u.new.to_numpy(dtype=np.int64)
        assert all(d>k)
        base=t.query('policy=="demand" and k==@k and view==0 and endpoints==0 and rate==4000 and bw==1')
        for r in base.itertuples():
            info={a:getattr(r,a) for a in NAMES}
            times=[];take=[]
            for j in range(0,len(d),8000):
                a=g[j:j+8000];b=d[j:j+8000]
                stalls=exposed(a,b,r.rate,r.bw,**info)
                times.append(np.minimum(a*1000/r.rate,stalls))
                take.append(stalls<a*1000/r.rate-1.e-8)
            dt=np.concatenate(times);yp=np.concatenate(take)
            assert np.isclose(dt.sum(),r.pay_ms,rtol=1e-10)
            assert len(d)==r.positive and yp.sum()==r.take and np.count_nonzero(dt>1000+1e-8)==r.gt1
            assert ((g[yp]*BYTE+STATE).sum())==r.fg_B
            check.append(dict(k=k,rule=r.rule,n=len(g),pulls=yp.sum(),ms_absolute_diff=abs(dt.sum()-r.pay_ms),gt1=r.gt1))
    write(check,out,'pipe_check')

def swe(t,out):
    src=pd.read_csv(out/'paths.csv').query('finish=="off"')
    actual=pd.read_csv(out/'joined.csv')
    chosen=t.query('policy=="demand" & k==2048 & view==0 & endpoints==0 & rate==4000 & bw==1')
    result=[];detail=[]
    for k in [512,2048]:
        s=src[src.name=='Short'+str(k)]
        for sample,ids in [('plan',s.id),('ex17',s[~s.end17].id)]+[('-'.join(key),w.id) for key,w in actual.groupby(['series','arm'])]:
            y=s[s.id.isin(ids)]
            p=y[y.p_lag>0]
            assert (p.rd-p.rp==p.p_lag).all() and (p.ap==p.rp).all()
            delta=p.p_lag.to_numpy(dtype=np.int64)
            d=p.wd.to_numpy(dtype=np.int64)
            assert min(d)>k
            for r in chosen.itertuples():
                info={a:getattr(r,a) for a in NAMES}
                for rate in [1000,4000,8000]:
                    for bw in [.25,1,5]:
                        if (bw!=1 or rate!=4000) and r.rule not in ['serial','layer','q500','x4','chunk512']:continue
                        stall=exposed(delta,d,rate,bw,**info)
                        cost=np.minimum(stall,delta*1000/rate)
                        tk=stall+1.e-8<delta*1000/rate
                        wire=delta*BYTE+STATE
                        per=p.assign(cost=cost).groupby('session').cost.sum()
                        result.append(dict(k=k,sample=sample,rule=r.rule,rate=rate,bw=bw,**info,
                                n=len(y),out=y.output.sum(),positive=len(delta),pulls=tk.sum(),fg_B=wire[tk].sum(),
                                no_pull=delta.sum()/rate,service_s=cost.sum()/1000,mean_ms=cost.sum()/len(y),
                                peak_chain_s=per.max()/1000,over_1s=(cost>1000+1e-8).sum(),
                                over_500=(cost>500+1e-8).sum(),zero=(cost<1.e-8).sum()))
                        if bw==1 and rate==4000 and sample=='plan' and r.rule in ['layer','serial','x4','q500','chunk512']:
                            for rr,tt,ss,ii in zip(p.itertuples(),cost,stall,tk):
                                detail.append(dict(k=k,id=rr.id,rule=r.rule,d=rr.wd,g=rr.p_lag,take=ii,pay_ms=tt,exposed_ms=ss))
    a=pd.DataFrame(result)
    b=pd.read_csv(out/'mirror_swe.csv').rename(columns=dict(link='bw',speed='rate'))
    qq=a.query('rule=="serial"').merge(b,on=['sample','k','bw','rate'],validate='one_to_one')
    assert len(qq)==len(b) and (qq.pulls_x==qq.pulls_y).all() and np.allclose(qq.total_s,qq.service_s)
    write(a,out,'pipe_swe');write(detail,out,'pipe_detail')
    print(a.query('sample in ["pilot-B","plan"] & bw==1 & rate==4000 & k==2048 & rule in ["serial","layer","x4","q500","chunk512","chunk2k"]')[['sample','rule','positive','pulls','fg_B','service_s','mean_ms','peak_chain_s','over_1s']].round(3).to_string(index=False))

def main():
    out=Path(sys.argv[1])
    cache=Path(sys.argv[2]) if len(sys.argv)>2 else None
    z=pd.read_csv(out/'pipe_weeks.csv')
    assert z.week.nunique()==16
    data=[]
    for sample,w in [('full',z),('last4',z[z.week>12]),('first12',z[z.week<=12])]:
        if sample!='full':w=w.query('endpoints==0 & view==0 & bw==1 & rate==4000')
        q=status(w.drop(columns='week').groupby(COLS,as_index=False).sum()).assign(sample=sample)
        data.append(q)
    t=data[0]
    assert t[t.view==0].n.eq(1160587).all()
    assert t.query('rule=="serial" & policy=="demand" & view==0 & k==2048 & bw==1 & rate==4000 & endpoints==0').gt1.iloc[0]==26483
    write(pd.concat(data,ignore_index=True),out,'pipe_summary')
    v=t.query('k==2048 & endpoints==0 & view==0 & rate==4000 & bw==1 & policy=="demand"')
    print(v[['rule','positive','take','repeat','reverse_TB','prior','gt1','gt500']].round(4).to_string(index=False))
    ext(t,cache,out)
    swe(t,out)
if __name__=='__main__':main()