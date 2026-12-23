"""Compare fixed-length prefixes of intact segments under different start choices.
No time simulation. Every cohort keeps the measured union depth of each session.
All older valid inputs form a no-eviction diagnostic; invalid rows are never served.
python -B cut_windows.py OUT
"""
from pathlib import Path
from itertools import groupby
import sys,json
from collections import Counter
import pandas as pd
import numpy as np
from audit import write,rows,ATT,PAGE,STATE
from ancestry import matrices,prior
SEED=20261223

def choices(v):
    runs=[]
    for ok,g in groupby(enumerate(v),key=lambda a:a[1]):
        if ok:
            a=list(g)
            if len(a)>1:runs.append((a[0][0],a[-1][0]+1))
    m=min(21,max(b-a for a,b in runs))
    feasible=[(a,b) for a,b in runs if b-a>=m]
    return [t for a,b in feasible for t in range(a,b-m+1)],feasible,m

def start(n,phase,runs,room):
    nom=(n-2)*phase*2//5
    opts=[(min(max(a,nom),b-room),b) for a,b in runs]
    return min(opts,key=lambda p:(abs(p[0]-nom),-p[1]))[0]

def measure(C,ok,w,n):
    cost=work=vbytes=vwork=cbytes=cwork=0
    severe=over=0
    indices_all=[i for i in range(w+1) if ok[i]]
    last_bad=max((i for i in range(w) if not ok[i]),default=-1)
    contiguous=list(range(last_bad+1,w+1))
    seen=[w]
    for i in range(w+1,w+n+1):
        assert ok[i]
        W=int(C[i,i]-1)
        def pair(idx):
            a,t=prior(C,i,idx)
            B=STATE+2*ATT*((W+PAGE-1)//PAGE-a//PAGE)
            return B,W-t
        B,t=pair(seen)
        c,u=pair(contiguous)
        h,v=pair(indices_all)
        cost+=B
        work+=t
        vbytes+=h
        vwork+=v
        cbytes+=c
        cwork+=u
        severe+=int(B>500000000)
        over+=int(B-h>200000000)
        for a in (indices_all,contiguous,seen):a.append(i)
    return dict(B=cost,work=work,saved_B=cost-vbytes,saved_work=work-vwork,
                cont_B=cost-cbytes,cont_work=work-cwork,
                any_saved=int(cost!=vbytes),large=severe,large_gap=over)

def simulate(out,x,meta,M,depth,analytic):
    table=[];obs=[];phase=[];legal=[]
    for sid,q in x.groupby('session'):
        info=q.iloc[0]
        n=int(q.seen.sum()) if depth is None else depth
        good=meta[meta.session==sid].target.notna().to_list()
        possible,runs,room=choices(good)
        assert n<=room-1
        ph=[start(len(good),i,runs,room) for i in range(3)]
        p=['early','middle','late'].index(info.phase)
        assert ph[p]==info.warmup and 1<=n and info.warmup in possible
        d={}
        for w in possible:
            v=measure(M[sid],good,w,n)
            d[w]=list(v.values())
            table.append(dict(session=sid,window=w,depth=n,measured_start=int(info.warmup==w),
                              nearest_early=int(w==ph[0]),nearest_middle=int(w==ph[1]),nearest_late=int(w==ph[2]),**v))
        obs.append(d[info.warmup])
        phase.append([d[z] for z in ph])
        legal.append(np.array([d[w] for w in possible],dtype=np.int64))
    obs=np.array(obs)
    phase=np.array(phase)
    keys=list(v)
    total=obs.sum(axis=0)
    assert len(obs)==32
    if depth is None:assert total[0]==x[x.seen].wire.sum() and total[1]==x[x.seen].exact.sum()
    expected=(phase*np.array([11/32,11/32,10/32])[None,:,None]).sum(axis=(0,1))
    uniform=sum(a.mean(axis=0) for a in legal)
    for label,z in [('chosen',total),('phase_reassign',expected),('uniform_legal',uniform)]:
        r=dict(scheme=label,depth=str(depth) if depth else 'union',count=sum(q['depth'] for q in table if q['measured_start']),**dict(zip(keys,z)))
        r.update(frac_B=r['saved_B']/r['B'],frac_work=r['saved_work']/r['work'])
        analytic.append(r)
    if depth is not None:return
    rng=np.random.default_rng(SEED)
    # 11 early + 11 middle + 10 late assignments, matching the selection program.
    # Separate stress: uniformly draw a legal start for each session. Not i.i.d. trials.
    count=20000
    choose=np.tile(np.arange(32)%3,(count,1))
    chosen=rng.permuted(choose,axis=1)
    samples={'phase_reassign':phase[np.arange(32),chosen].sum(axis=1),
             'uniform_legal':sum(a[rng.integers(len(a),size=count)] for a in legal)}
    cases=[]
    for k,vals in samples.items():
        for i,key in enumerate(keys+['fraction_bytes','fraction_work']):
            if i<len(keys):
                v=vals[:,i];a=total[i]
            else:
                j=i-len(keys);v=vals[:,j+2]/vals[:,j];a=total[j+2]/total[j]
            cases.append(dict(scheme=k,metric=key,observed=a,draws=count,seed=SEED,mean=v.mean(),
                       p05=np.quantile(v,.05),p50=np.median(v),p95=np.quantile(v,.95),p99=np.quantile(v,.99),
                       ge=(v>=a-1e-12).mean(),gt=(v>a+1e-12).mean(),nonzero=(v>0).mean()))
    write(cases,out,'cut_sensitivity')
    write(table,out,'cut_windows')
    print(len(table), 'legal starts, measured depth',x.seen.sum())
    print(pd.DataFrame(cases).query("metric=='fraction_bytes'").round(5).to_string(index=False))

def main():
    out=Path(sys.argv[1]);x=pd.read_csv(out/'plan.csv')
    meta=pd.read_csv(out/'render_boundaries.csv')
    M,check=matrices(out)
    analytic=[]
    for n in [None,1,4,8,12,20]:simulate(out,x,meta,M,n,analytic)
    write(analytic,out,'cut_expectations')
    print(pd.DataFrame(analytic)[['scheme','depth','count','B','work','saved_B','saved_work','frac_B','frac_work']].round(4).to_string(index=False))

if __name__=='__main__':main()
