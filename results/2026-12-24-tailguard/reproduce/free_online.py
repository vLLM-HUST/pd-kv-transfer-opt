"""One-pass placement on FreeInference input-block history. No future-dependent policy.
Shares the exact same optional credit guard as online.py. Local replay only.
"""
import numpy as np
from pathlib import Path
import pandas as pd
from collections import defaultdict, Counter
import sys,time
from online import rules, Credit, decision, F, show, ratios
from free_lru import weeks
from audit import write
from free_chain import look,put

def prepare(events0):
    # Work and position counts are integers. The dense state consists of the
    # already seen prefix-run lengths at P, one per (session, position, block id).
    issued={};base={};extra={512:{},2048:{}}
    index=0;events=[];sg=0
    for start,end,s,j,part,path,W,typical,chain in sorted(events0,key=lambda u:(u[0],u[2],u[3])):
        if not chain:continue
        if not j:base[s]={};issued[s]=({},sg);sg+=1
        table,oid=issued[s]
        # Preserve the run key convention checked in free_chain.py.
        z=[];p=0
        for l in range(0,len(path),2):
            key=(p,path[l])
            if key not in table:table[key]=index;index+=1
            q=path[l+1];z.append((table[key],q));p+=q
        assert p==W
        h=look(base[s],path);put(base[s],path)
        demand=16*(W-h)
        check=[]
        for k,r in extra.items():
            if not j:r[s]={}
            if not j or demand>k:
                x=h-look(r[s],path)
                put(r[s],path);check.append(16*x)
            else:check.append(0)
        events.append((part,oid,j,z,W*16,demand,typical,check))
    return events,index,sg

KEYS='n selected work forward_units used saved d_area p_relief repeat events gt8192 gt8192_extra'.split()
def replay(data,config):
    events,index,segs=data
    k,floor,bound,name=config
    budget=defaultdict(Credit)
    P=[0]*index;streak=[0]*segs
    counts=[([0]*len(KEYS)) for t in (0,1)]
    for site,s,j,path,W,d,typical,check in events:
        # At segment entry both sides have the prefix. They never share across segments here.
        if not j:
            for a,l in path:P[a]=l
            continue
        r=0
        for a,l in path:
            c=P[a]
            if c>=l:r+=l
            else:
                r+=c;break
        lag=W-16*r-d
        take=decision(budget[site],config,W,d,lag,j,streak[s])
        if take:
            lag=0;streak[s]+=1
        else:
            for a,l in path:
                if P[a]<l:P[a]=l
            streak[s]=0
        if name=='short':assert lag==check[int(k==2048)]
        benefit=d+F if d else 0
        for h in range(1+int(typical)):
            v=counts[h]
            v[0]+=1;v[2]+=d;v[3]+=benefit
            if take:
                v[1]+=1;v[4]+=d;v[5]+=benefit;v[6]+=d*(2*W-d+1)//2;v[7]+=d
            elif lag:
                v[7]-=lag;v[8]+=lag;v[9]+=1
                if lag>8192:v[10]+=1;v[11]+=lag
    return [dict(zip(KEYS,v)) for v in counts]

def main():
    scratch,out=map(Path,sys.argv[1:3])
    small='--test' in sys.argv
    begin=time.monotonic();scratch_counts=defaultdict(Counter)
    configs=list(rules())
    for wk,events in weeks(scratch,out,1 if small else None):
        data=prepare(events)
        for config in configs:
            total=replay(data,config)
            for view,val in zip(('all','no_eval_cap256'),total):
                assert val['used']-val['repeat']==val['p_relief']
                for scope in ['overall','first12' if wk<=12 else 'last4','week_'+str(wk)]:
                    scratch_counts[(scope,view,config)].update(val)
        print('week',wk,'seq',len(data[0]),round(time.monotonic()-begin,3),flush=True)
    records=[]
    for (sample,view,config),data in scratch_counts.items():
        k,goal,bound,name=config
        records.append(dict(dataset='free',sample=sample,view=view,k=k,floor=goal,area=bound,policy=name,**data))
    t=ratios(records)
    whole=t[t.view=='all']
    assert (whole.used_rate<=1).all() and (whole.loc[whole.area,'area_rate']<=1).all()
    assert (100*whole.retained+1e-8>=whole.floor).all()
    if not small:
        base=pd.read_csv(out/'free_curve.csv')
        for r in t[(t.policy=='short')&(t['sample']=='overall')].itertuples():
            b=base[(base.dataset=='chain')&(base.group==r.view)&(base.kind=='block')&(base.limit==r.k)].iloc[0]
            assert r.n==b.n and r.work==b.total_work and r.used==b.work and r.repeat==b.extra and r.selected==b.selected
        write(t,out,'free_online')
    show(t[(t['sample']=='overall')&(t.view=='all')&(t.floor>=95)])
if __name__=='__main__':main()