"""Single-link feasibility of reproducing the *observed* readiness schedule.

Preserves each observed release and each deadline. Does not simulate new schedules
or P/D token service. Alternative histories/packing/local work are deletion tests.
python -B pressure.py OUT
"""
import sys, heapq, math
from pathlib import Path
import pandas as pd
import numpy as np
from audit import STATE,PAGE,ATT,write
from contrast import critical
BYTE=2*ATT//PAGE

def edf(rel,due,srv):
    """Continuous ideal preemptive EDF. Returns max positive lateness only."""
    jobs=sorted((float(r),float(d),float(w)) for r,d,w in zip(rel,due,srv) if w>0)
    pend=[];i=0;now=0;late=0;done=0
    while i<len(jobs) or pend:
        if not pend:now=max(now,jobs[i][0])
        while i<len(jobs) and jobs[i][0]<=now+1e-11:
            r,d,w=jobs[i]
            heapq.heappush(pend,(d,w));i+=1
        d,w=heapq.heappop(pend)
        capacity=jobs[i][0]-now if i<len(jobs) else float('inf')
        if w>capacity+1e-11:
            heapq.heappush(pend,(d,w-capacity));now+=capacity
        else:
            now+=w;late=max(late,now-d);done+=1
    assert done==len(jobs)
    return late

def solve(x,rel='queue_at',due='first_at',rate=1.0):
    # One vectorized scan with an independent preemptive EDF check.
    b=x.b.to_numpy(dtype=np.float64)/(125e6*rate)
    rt=x[rel].to_numpy()
    dt=x[due].to_numpy()
    assert (rt<dt).all()
    i=np.argsort(rt)[::-1]
    j=np.argsort(dt)
    use=((rt[j][None,:]>=rt[i][:,None])*b[j]).cumsum(axis=1)
    span=dt[j][None,:]-rt[i][:,None]
    util=use/np.where(span>0,span,np.inf)
    delta=np.where(use>0,use-span,-np.inf)
    u,v=np.unravel_index(delta.argmax(),delta.shape)
    h,k=np.unravel_index(util.argmax(),util.shape)
    extra=max(0,delta[u,v])
    assert abs(edf(rt,dt,b)-extra)<1e-6
    r=rt[i[u]];d=dt[j[v]]
    sel=(rt>=r)&(dt<=d)&(b>0)
    assert abs(b[sel].sum()-use[u,v])<1e-6
    rpeak=rt[i[h]];dpeak=dt[j[k]]
    ps=(rt>=rpeak)&(dt<=dpeak)&(b>0)
    return dict(excess_s=extra,density_gbps=util[h,k]*rate,work_s=use[u,v],duration_s=d-r,
                start=r,stop=d,critical_n=sel.sum(),critical='|'.join(x.id[sel]),
                peak_start=rpeak,peak_end=dpeak,peak_n=ps.sum(),peak='|'.join(x.id[ps]),
                single_gap=max(0,(b-dt+rt).max()),infeasible_singles=int((b>dt-rt).sum()))

def main():
    out=Path(sys.argv[1])
    x=pd.read_csv(out/'plan.csv').merge(pd.read_csv(out/'before_warm.csv'),on='id',validate='1:1')
    d=pd.read_csv(out/'joined.csv').merge(x[['id','W','best','base','wire','exact','pre_A','pre_R','valid_A','valid_R',
             'cont_A','cont_R','first','turn','last_role','all_prior_lcp','all_prior_legal']],on='id',validate='m:1')
    d['shared']=d.groupby(['series','id']).id.transform('size')==2
    d['p_end']=d.start_s+d.p_s
    d['queue_at']=d.p_end+d.d_q_s
    d['ready']=d.queue_at+d.kv_s
    d['first_at']=d.start_s+d.ttft_s
    # Best shared ATT span (adds no recurrent state for a partial match).
    # Here best is the longest common prefix capped by W. The measured requests
    # never require D's final unshared token in their matching previous prompt.
    assert ((d.best<=d.W) & (d.wire_B==d.wire)).all()
    tab=[]
    for (series,arm),arm_data in d.groupby(['series','arm'],sort=False):
        for history,(ca,cr) in {'warm':(None,None),'all':('pre_A','pre_R'),
                               'valid':('valid_A','valid_R'),'contig':('cont_A','cont_R')}.items():
            a=arm_data.reset_index(drop=True).copy()
            suffix=a.exact if ca is None else np.minimum(a.exact,a.W-a[cr])
            cover=a.best if ca is None else np.maximum(a.best,a[ca])
            paged=a.W-cover//PAGE*PAGE
            z=STATE+2*ATT*((a.W+PAGE-1)//PAGE-cover//PAGE)
            if history=='warm':assert (z==a.wire_B).all()
            if history=='all':assert (a.W-suffix==a.all_prior_legal).all()
            for name,w in [('page',z),('tail',STATE+BYTE*paged),('slice',STATE+BYTE*(a.W-cover)),
                           ('anchor',STATE+BYTE*suffix)]:
                for limit in [0,512,2048,8192]:
                    if limit and name not in ['page','slice']:continue
                    rem=w.where(suffix>limit,0) if limit else w
                    a['b']=rem
                    for population,mask in [('all',a.W>0),('same',a.shared),('later',a.turn>a['first'])]:
                        if population!='all' and ((history not in ('warm','valid')) or name not in ('page','slice') or limit):continue
                        y=a[mask]
                        opts=[('queue_at','first_at',1),('queue_at','first_at',.9),('queue_at','first_at',.8),
                              ('start_s','first_at',1),('p_end','first_at',1),('queue_at','ready',1)]
                        if population!='all' or arm!='A' or name not in ('page','slice'):
                            opts=opts[:1]
                        for rel,due,rate in opts:
                            ans=solve(y,rel,due,rate)
                            if history=='warm' and name=='page' and not limit and rate==1 and due=='first_at':
                                g=critical(y,'wire_B',rate,rel)
                                assert abs(ans['excess_s']-max(0,g['excess']['excess_s']))<1e-7
                                assert abs(ans['density_gbps']-g['peak']['score'])<1e-7
                            tab.append(dict(series=series,arm=arm,cohort=population,history=history,packing=name,
                                drop=limit,release=rel,due=due,rate=rate,n=len(y),omit=(y.b==0).sum(),
                                omitted_tokens=suffix[(a.b==0)&mask].sum(),B=y.b.sum(),tokens=y.output.sum(),**ans))
    write(tab,out,'pressure')
    p=pd.DataFrame(tab)
    z=p.query("arm=='A' & cohort=='all' & release=='queue_at' & due=='first_at' & rate==1 & packing in ('page','slice') & drop in (0,512,2048)")
    print(z[['series','history','packing','drop','omit','B','density_gbps','excess_s','critical_n','single_gap']].round(4).to_string(index=False))

if __name__=='__main__':main()
