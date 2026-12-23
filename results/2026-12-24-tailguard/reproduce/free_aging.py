"""Two-site, expiring block prefix experiment using the FreeInference public tracing clock.
Policy-independent entry times. No time, throughput, arrival or capacity extrapolation.
A segment has one initial request persisted at both sites and at least one follow-up.
"""
import json,sys,random
from pathlib import Path
from collections import defaultdict,Counter
import numpy as np
import pandas as pd
from free_chain import read,segments,files,flatten,encode
from audit import write
TTLS=(60,300,900,3600,86400)
KVALUES=(512,2048)
def hit(pool,r,now):
    pos=0
    for j in range(0,len(r),2):
        a=r[j+1]
        # Each skyline is a sequence (height,expiration) with heights
        # decreasing and expiration times increasing. The tallest valid one
        # supplies the RLE block span at this start point.
        tiers=pool.get((pos,r[j]))
        if tiers is None:return pos
        for h,t in tiers:
            if t>now:
                if h<a:return pos+h
                break
        else:return pos
        pos+=a
    return pos

def update(pool,r,count,now,ttl):
    """Publish the first count complete blocks. Return marginal block x ms.
    Lifetime is [event_time,event_time+TTL). Account for interval overlap,
    even across the end of the trace. No premature terminal eviction.
    """
    pos=0;cost=count*ttl;end=now+ttl
    for j in range(0,len(r),2):
        if pos>=count:break
        key=pos,r[j];h=min(r[j+1],count-pos);a=pool.get(key)
        if a:
            # Compute intersection of the active skyline with the new rectangle.
            p=0
            for size,t in reversed(a):
                if t<=now:break
                top=min(h,size)
                cost-=(top-p)*(t-now);p=top
                if p>=h:break
            if a[0][0]<=h or a[-1][1]<=now:pool[key]=[(h,end)]
            else:
                while a and a[-1][0]<=h:a.pop()
                if a and a[0][1]<=now:
                    a[:]=[(n,ex) for n,ex in a if ex>now]
                a.append((h,end))
        else:pool[key]=[(h,end)]
        pos+=h
    assert pos==count and cost>=0
    return cost

def check():
    """Explicit dictionary per block, independent of the compressed representation."""
    rng=random.Random(125);q=[];pool={};truth={};ts=0;b=1
    for i in range(2000):
        base=rng.choice(q) if q else []
        n=rng.randrange(len(base)+1);b+=rng.randrange(3)
        vals=base[:n]+list(range(b,b+rng.randrange(1,30)))
        b=vals[-1]+1;q.append(vals)
        if rng.random()<.4:vals=rng.choice(q)
        r=encode(vals);ts+=rng.randrange(0,5)
        m=next((j for j,v in enumerate(vals) if truth.get(v,0)<=ts),len(vals))
        assert m==hit(pool,r,ts)
        size=len(vals) if rng.random()<.8 else m
        c=update(pool,r,size,ts,60)
        debt=0
        for v in vals[:size]:
            debt+=ts+60-max(ts,truth.get(v,0))
            truth[v]=ts+60
        assert c==debt

def run_ledger(g,sec,k,base=None,mode='end'):
    ttl=sec*1000
    # The two counterfactuals see identical D state, hence identical actions.
    p={};pr={}
    first=g[0];time=first['end' if mode=='end' else 'start']
    full=sum(first['r'][1::2])
    c=update(p,first['r'],full,time,ttl)
    cr=update(pr,first['r'],full,time,ttl)
    Dwork=choose=pre=preR=count=countR=cat=catR=cold=coldR=touched=keep=0
    extra8=extra8r=0
    for u,(total,d) in zip(g[1:],base):
        start=u['start'];end=u['end' if mode=='end' else 'start'];r=u['r']
        b=hit(pr,r,start)
        assert b<=d
        if (total-d)*16<=k:
            choose+=1;Dwork+=total-d
            # Renew only matching old P blocks already resident at lookup.
            # The main version assumes the metadata can pin those blocks until
            # completion. Our token-time proxy counts only post-update storage.
            if b:
                cr+=update(pr,r,b,end,ttl);touched+=1;keep+=b
        else:
            a=hit(p,r,start)
            assert a<=b
            x=d-a;y=d-b
            count+=int(x>0);countR+=int(y>0)
            cat+=int(x*16>8192);catR+=int(y*16>8192)
            cold+=int(a==0 and d>0);coldR+=int(b==0 and d>0)
            extra8+=x*(x*16>8192);extra8r+=y*(y*16>8192)
            pre+=x;preR+=y
            c+=update(p,r,total,end,ttl)
            cr+=update(pr,r,total,end,ttl)
    return dict(local=choose,D=Dwork*16,extra=pre*16,extraR=preR*16,n_extra=count,n_extraR=countR,
                gt8=cat,gt8R=catR,miss=cold,missR=coldR,heavy=extra8*16,heavyR=extra8r*16,
                cost_P=c,cost_PR=cr,refresh=touched,refreshed_tokens=keep*16)

def baseline(g,sec,mode):
    d={};ttl=sec*1000;ca=0;entries=[];vol=0;work=0
    for u in g:
        r=u['r'];n=sum(r[1::2]);a=hit(d,r,u['start'])
        end=u['end' if mode=='end' else 'start']
        ca+=update(d,r,n,end,ttl)
        entries.append((n,a));vol+=n;work+=n-a
    root=entries[0][0]
    return entries[1:],dict(n=len(g)-1,root=root*16,total_input=(vol-root)*16,base=(work-root)*16,cost_all=ca)

def main():
    cache,out=map(Path,sys.argv[1:3])
    check()
    trial='--test' in sys.argv
    meta=files(out/'free_shards.csv')
    groups=defaultdict(Counter)
    for sid,wk,index,q in read(cache,meta[:5] if trial else meta):
        if sid%1000==0:print('session',sid,flush=True)
        if q['depth']>0:continue
        for g in segments(q['items']):
            if len(g)<2:continue
            maxW=16*max(sum(u['r'][1::2]) for u in g)
            tags=['all','last4' if wk>12 else 'first12','week_'+str(wk)]
            if q['harness']!='eval:swe-bench':
                tags.append('no_eval')
                if maxW<=262144:tags.append('no_eval_cap256')
            if all(u['start']-g[j-1]['end']<=900000 for j,u in enumerate(g) if j):
                tags.append('within_15min')
            for ttl,mode in [(t,'end') for t in TTLS]+[(900,'start')]:
                b,rec=baseline(g,ttl,mode)
                for k in KVALUES:
                    r=run_ledger(g,ttl,k,b,mode)
                    r.update(rec);r['segments']=1
                    assert r['extra']>=r['extraR'] and r['cost_P']<=r['cost_PR']<=r['cost_all']
                    for t in tags:groups[(ttl,k,mode,t)].update(r)
    metric=[]
    for (ttl,k,mode,grp),r in sorted(groups.items()):
        base=r['base'];cost=r['cost_all']
        assert r['D']<=base
        if not trial and grp=='all':assert r['n']==1160587
        z=dict(ttl_s=ttl,limit=k,clock=mode,group=grp,**r,D_fraction=r['D']/base,
              share=r['local']/r['n'],ratio=r['extra']/r['D'],ratioR=r['extraR']/r['D'],
              p_relief=(r['D']-r['extra'])/base,p_reliefR=(r['D']-r['extraR'])/base,
              pct_regained=(r['extra']-r['extraR'])/base,cost_extra_vs_direct=(r['cost_PR']-r['cost_P'])/r['cost_P'],
              cost_share=r['cost_P']/cost,costR_share=r['cost_PR']/cost)
        metric.append(z)
    if not trial:write(metric,out,'free_aging')
    print(pd.DataFrame(metric).query('group=="all"')[['ttl_s','limit','clock','share','D_fraction','ratio','ratioR','p_relief','p_reliefR','cost_extra_vs_direct']].round(5).to_string(index=False),flush=True)
if __name__=='__main__':main()