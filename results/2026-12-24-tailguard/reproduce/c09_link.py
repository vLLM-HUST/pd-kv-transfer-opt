"""Compare minimum useful single-link rates with fixed C09 client releases and first outputs.
The counterfactual uses the observed full native per-ID D hit at each respective rate.
Preemptive, divisible, no computation or additional delays unless explicitly labelled.
"""
import sys,heapq
from pathlib import Path
import numpy as np
import pandas as pd
from audit import STATE,ATT,PAGE,write
from pressure import edf
K=2*ATT//PAGE;NS=10**9

def build(src,out):
    from c09_recheck import analyze
    data,_=analyze(src);li=[]
    for name,x in data.items():
        if name.startswith('round-') or name.startswith('choice-'):
            q=pd.DataFrame(dict(arm=name,request=x.index.values,local=x.local.astype(int),
                tokens=x.external_tokens.fillna(0).astype(int),descriptor=x.descriptor_bytes.astype(np.int64),
                ready_ns=(x.ready_s*NS).round().astype(np.int64),first_ns=(x.first_s*NS).round().astype(np.int64),
                p_forward_ns=(x.forward.fillna(0)*NS).round().astype(np.int64)))
            q=q.reset_index(drop=True)
            assert (q.local==(q.tokens==0)).all()
            assert (q.descriptor==pack(q.tokens,PAGE)).all()
            li.append(q)
    write(pd.concat(li,ignore_index=True),out,'c09_native_clock')

def pack(z,h):
    assert PAGE%h==0
    return np.where(z>0,STATE+K*((z+h-1)//h*h),0).astype(np.int64)

def busy(rel,due,B,rate):
    # Time in seconds. Return both the maximum lateness and its deadline.
    order=sorted(zip(rel,due,B/(125e6*rate)))
    i=0;now=0.;late=0.;win=0.;q=[]
    while i<len(order) or q:
        if not q:now=max(now,order[i][0])
        while i<len(order) and order[i][0]<=now+1e-11:
            r,d,w=order[i];i+=1;heapq.heappush(q,(d,w))
        t,w=heapq.heappop(q)
        avail=order[i][0]-now if i<len(order) else np.inf
        if w>avail+1e-11:
            heapq.heappush(q,(t,w-avail));now+=avail
        else:
            now+=w
            if now-t>late:late=now-t;win=t
    return late,win

def boundary(rel,due,B,cap):
    # A failing EDF test produces a violating deadline. Search all releases against
    # that one deadline and raise the candidate rate to the strongest such bound.
    keep=B>0
    rel=rel[keep];due=due[keep];B=B[keep]
    assert (due>rel).all()
    rate=B.sum()/125e6/(due.max()-rel.min());d=due.max();a=rel.min()
    maxlate=edf(rel,due,B/(125e6*cap))
    for iteration in range(512):
        lag,deadline=busy(rel,due,B,rate)
        if lag<1e-8:break
        take=np.flatnonzero(due<=deadline)
        p=take[np.argsort(rel[take])[::-1]]
        rates=np.cumsum(B[p],dtype=np.int64)/125e6/(deadline-rel[p])
        k=np.argmax(rates)
        assert rates[k]>rate
        rate=rates[k];d=deadline;a=rel[p[k]]
    else:raise RuntimeError('nonconvergence')
    dense=(due<=d)&(rel>=a)
    assert abs(rate-B[dense].sum()/125e6/(d-a))<1e-7
    assert edf(rel,due,B/(125e6*rate))<1e-7
    assert edf(rel,due,B/(125e6*(rate-1e-4)))>1e-9
    return dict(total_B=B.sum(),n=len(B),excess_at_line=maxlate,min_rate=rate,
                peak_begin=a,peak_end=d,peak_count=dense.sum(),peak_B=B[dense].sum(),passes=iteration+1)

def main(out):
    by={k:x.set_index('request').sort_index() for k,x in pd.read_csv(out/'c09_native_clock.csv').groupby('arm')}
    link=[];tiny=[]
    for label,keys,cap in [('choice-12p5',['round-1-12p5','round-4-12p5'],50),('choice-25',['round-2-25','round-3-25'],100)]:
        q=by[label];local=q.local==1
        def run(x,w,treatment,source,slice_):
            a=x.ready_ns.to_numpy()/NS;t=x.first_ns.to_numpy()/NS
            ans=boundary(a,t,np.asarray(w),cap)
            link.append(dict(arm=label,clock=x.arm.iloc[0],assignment=treatment,hit_source=source,grain=slice_,cap=cap,**ans))
        run(q,q.descriptor,'measured',label,PAGE)
        run(q,pack(q.tokens,1),'observed_split',label,1)
        for key in keys:
            n=by[key]
            assert (q.index==n.index).all() and (n.local==0).all()
            run(n,n.descriptor,'measured',key,PAGE)
            for h in [PAGE,1024,512,256,128,1]:
                z=pack(n.tokens,h)
                run(q,z,'all_PD',key,h)
                # Do not mix a service-time diagnostic into the ideal link-only test.
                time=(q.first_ns-q.ready_ns).to_numpy()/NS
                p=n.p_forward_ns.to_numpy()/NS
                late=(time<p+z/(125e6*cap))
                tiny.append(dict(arm=label,hit_source=key,grain=h,cap=cap,n_late=late.sum(),
                        local_late=late[local].sum(),too_late_before_link=(time<p).sum(),
                        max_late_s=(p+z/(125e6*cap)-time).max(),min_margin_s=(time-p-z/(125e6*cap)).min()))
            # Use measured choice-arm D hits where remote, native hits only for those reverted to PD.
            for h in [PAGE,1024,512,1]:run(q,pack(q.tokens.where(~local,n.tokens),h),'mixed_hits',key,h)
            # No full hit: each positive suffix needs at least one physical page.
            assert (n.tokens>=1).all()
        run(q,np.full(len(q),STATE+2*ATT,dtype=np.int64),'one_page_floor','ideal_each_one',PAGE)
    write(link,out,'c09_link');write(tiny,out,'c09_charge')
    print(pd.DataFrame(link).query('assignment in ["all_PD","measured","one_page_floor"]').round(4).to_string(index=False))
if __name__=='__main__':
    if len(sys.argv)>2:build(Path(sys.argv[1]),Path(sys.argv[2]))
    main(Path(sys.argv[-1]))