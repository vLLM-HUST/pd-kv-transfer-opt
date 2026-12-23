"""Complementary verification by priority simulation and exhaustive small instances.
These are feasible schedules ONLY on a fluid constant-rate link with zero P and D
costs. Real hardware or the burst-limited clock cannot be inferred from them.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import itertools,sys
from tcp_relay import load_fixed, table, lower, segments, scenario, UNIT, N, O, write

def serve(r,h,order):
    # Simulate a preempt-resume priority queue. Numerical ties go to completion.
    t=min((r[i] for i in order),default=0.)
    left={int(i):h for i in order};done={}
    while left:
        waiting=[r[i] for i in left if r[i]>t+1e-10]
        avail=[i for i in order if i in left and r[i]<=t+1e-10]
        if not avail:
            t=min(waiting);continue
        j=avail[0]
        step=min([left[j]]+[x-t for x in waiting])
        left[j]-=step;t+=step
        if left[j]<1e-10:
            done[j]=t
            del left[j]
    assert all(v-r[i]>=h-1e-9 for i,v in done.items())
    return done

def enumerate_test(r,h,d):
    n=len(r)
    actual=np.full(n+1,10**8,dtype=int)
    for k in range(n+1):
        for perm in itertools.permutations(range(n),k):
            done=serve(r,h,perm)
            actual[k]=min(actual[k],sum((d[i]<t-1e-10).sum() for i,t in done.items()))
    # Compare to relaxation on all streams, and to independent-segment calculation.
    whole=lower(table(r,h,0),d)
    group=scenario(r,{'d':d},h,0)['d']
    assert np.array_equal(actual,whole) and np.array_equal(whole,group)
    for b in (.01,.1):
        assert (scenario(r,{'d':d},h,b)['d']<=actual).all()
    return sum(1 for k in range(n+1) for _ in itertools.permutations(range(n),k))

def options(r,h,d):
    # Reconstruct a service order for every coverage level. No burst credit needed.
    t=table(r,h,0)
    m,pop,edges=t
    v=np.full(len(m),10**8,dtype=int);v[0]=0
    parent=np.full(len(m),-1,dtype=int)
    for i,q in edges:
        new=v[q^(1<<i)]+np.searchsorted(d[i],m[q]-1e-10)
        mask=new<v[q]
        parent[q[mask]]=i
        v[q]=np.minimum(v[q],new)
    results=[]
    for q in pop:
        idx=q[np.argmin(v[q])]
        cost=v[idx];rev=[]
        while idx:
            j=parent[idx]
            assert j>=0
            rev.append(j);idx^=1<<j
        order=rev[::-1]
        sim=serve(r,h,order)
        check=sum((d[i]<t-1e-10).sum() for i,t in sim.items())
        assert check==cost,(cost,check)
        results.append((cost,order))
    return results

def realise(r,h,d):
    dp={0:(0,[])}
    for g in segments(r,h):
        q=options(r[g],h,d[g])
        nd={}
        for k,(v,seq) in dp.items():
            for j,(a,sub) in enumerate(q):
                if k+j not in nd or v+a<nd[k+j][0]:
                    nd[k+j]=(v+a,seq+[int(g[i]) for i in sub])
        dp=nd
    return dp

def main(src,out):
    rand=np.random.default_rng(404)
    how=0
    for n in range(1,8):
        for k in range(6):
            r=np.cumsum(rand.integers(0,14,size=n)*.25)
            h=[.75,1.,1.5,2.,2.5,3.][k]
            d=r[:,None]+np.sort(rand.integers(1,41,size=(n,10))*.25,axis=1)
            how+=enumerate_test(r,h,d)
    print('enumerated priorities, including empty',how)
    rec=load_fixed(src,out);r=rec[5]['rel'];d=rec[5]['abs'][:,1:];h=UNIT*8e-9
    dp=realise(r,h,d)
    raw=pd.read_csv(out/'tcp_relay_k.csv')
    left=raw[(raw.bytes_assumed==UNIT)&(raw.goal=='every')&(raw.gbps==1)].set_index('k').lower
    eq=scenario(r,{'d':d},h,0)['d']
    assert len(dp)==N+1
    rows=[];witness=[]
    for k,(v,seq) in sorted(dp.items()):
        assert v==eq[k] and v>=left[k]
        sim=serve(r,h,seq)
        cost={i:sum(d[i]<t-1e-10) for i,t in sim.items()}
        assert sum(cost.values())==v
        rows.append(dict(k=k,lower=left[k],no_burst=v,gap=v-left[k],fully_relayed=sum(a==O-1 for a in cost.values())))
        if k in [70,90,95,99,100]:
            for rank,i in enumerate(seq):witness.append(dict(k=k,priority=rank,pos=i,arrival_s=r[i],
                       complete_s=sim[i],relay=cost[i],ttft_s=rec[5]['tt'][i]))
    write(rows,out,'tcp_relay_check');write(witness,out,'tcp_relay_witness')
    # Perturb release/target conventions, preserving each original sequence of response deadlines.
    checks=[]
    for name,z in [('5_actual',r),('1_actual',rec[1]['rel']),('plan',rec[5]['plan']-rec[5]['plan'][0]),
                   ('regular',np.arange(N)*2.)]:
        a=scenario(z,{'d':rec[5]['epochs'][:,1:]+z[:,None]},h,.01)['d']
        checks.append(dict(release=name,k100=a[100],k99=a[99],k90=a[90],k70=a[70],
               max_k_six_point_two=int(np.flatnonzero(a<=N*O*.062)[-1])))
    write(checks,out,'tcp_relay_clock')
    print(pd.DataFrame(rows).iloc[[70,90,95,99,100]].to_string(index=False))
    print(pd.DataFrame(checks).to_string(index=False))
if __name__=='__main__':main(*map(Path,sys.argv[1:3]))
