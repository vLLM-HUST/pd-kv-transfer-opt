"""A fixed-slot relaxation for the archived whole-suffix trial. No online speed estimate.
Inputs: C09 root and evidence directory, or just evidence with c09_clock.csv already present.
All event times are from the client, except for one scheduler duration (no clock subtraction).
"""
import sys,math
from pathlib import Path
from collections import deque
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
from audit import write
NS=10**9

def make(src,dst):
    from c09_recheck import analyze
    data,_=analyze(src)
    cols=['arm','request','D','local','eligible','ready','first','end','wait','passes','positions']
    tables=[]
    for k,x in data.items():
        if not k.startswith('choice-'):continue
        u=pd.DataFrame(index=x.index)
        u['arm']=k;u['request']=x.index;u['D']=x.D
        u['local']=x.local.astype(int);u['eligible']=x.eligible_for_local.astype(int)
        for new,old in zip(['ready','first','end','wait'],['ready_s','first_s','end_s','defer']):
            u[new]=(x[old].fillna(0)*NS).round().astype(np.int64)
        u['passes']=x.passes.fillna(0).astype(int)
        u['positions']=x.prompt_tokens-2048
        assert (u.wait<=u['first']-u.ready).all() and (u.wait>=0).all()
        tables.append(u[cols])
    write(pd.concat(tables,axis=0),dst,'c09_clock')

def greedy(df,limit,pre=0,post=0):
    """All 3 arguments in ns. A slot first can serve any request released <= first+pre.
    Timely if first <= released+limit+post. EDF among live requests, expired as fallback.
    Never idle. A slot only consumed by an expired request if no live one is waiting.
    """
    arrivals=np.sort(df.ready.to_numpy())
    events=np.sort(df['first'].to_numpy())
    live=deque();expired=deque();i=0
    elapsed=[]
    for end in events:
        while i<len(arrivals) and arrivals[i]<=end+pre:
            live.append(arrivals[i]);i+=1
        while live and live[0]+limit+post<end:expired.append(live.popleft())
        assert live or expired
        arrival=(live if live else expired).popleft()
        elapsed.append(end-arrival)
    assert i==len(df) and not live and not expired
    return np.array(elapsed,dtype=np.int64)

def optimum(df,limit,pre=0,post=0):
    return int((greedy(df,limit,pre,post)>limit+post).sum())

def independent(df,limit,pre=0,post=0):
    """Maximum matching allowing all expired requests to disappear. Return a Hall witness."""
    ar=np.sort(df.ready.to_numpy());sl=np.sort(df['first'].to_numpy());dt=sl[None,:]-ar[:,None]
    legal=(dt>=-pre)&(dt<=limit+post)
    m=maximum_bipartite_matching(csr_matrix(legal),perm_type='column')
    reachable=m<0
    while reachable.any():
        slots=legal[reachable].any(axis=0)
        nxt=reachable.copy()
        nxt[~reachable]=slots[m[~reachable]]
        if (nxt==reachable).all():break
        reachable=nxt
    groups=np.split(ar[reachable],np.flatnonzero(np.diff(ar[reachable])>limit+pre+post)+1)
    cert=[]
    for seq in groups:
        if len(seq)==0: continue
        a=seq[0];b=seq[-1];left=a-pre;right=b+limit+post
        n=int(((ar>=a)&(ar<=b)).sum())
        k=int(((sl>=left)&(sl<=right)).sum())
        assert n==len(seq) and n>=k
        cert.append(dict(a_ns=a,b_ns=b,lo_ns=left,hi_ns=right,n=n,slots=k,debt=n-k))
    assert sum(x['debt'] for x in cert)==int((m<0).sum())==optimum(df,limit,pre,post)
    return cert

def grid(l,r,limit,h):
    """Max disjoint overload over a coarse grid. The certificate is checkable separately."""
    arr=np.sort(l.ready);sl=np.sort(l['first'])
    N=int(np.ceil(max(sl)/h))+3
    best=np.zeros(N,dtype=int);path=[[] for _ in range(N)]
    starts=np.arange(N,dtype=np.int64)*h
    p=np.searchsorted(arr,starts,side='left')
    q=np.searchsorted(sl,starts,side='left')
    right=np.searchsorted(arr,starts,side='right')
    rightc=np.searchsorted(sl,starts+limit,side='right')
    f=-10**6;k=-1
    for j in range(N):
        prv=(starts[j]-limit-1)//h
        adj=q[j]-p[j]+(best[prv] if prv>=0 else 0)
        if adj>f:f=adj;k=j;pre=path[prv] if prv>=0 else []
        best[j]=best[j-1];path[j]=path[j-1]
        cand=f+right[j]-rightc[j]
        if cand>best[j]:
            a=starts[k];b=starts[j]
            c=right[j]-p[k];ss=rightc[j]-q[k]
            best[j]=cand
            path[j]=pre+[dict(begin=a/NS,last_arrival=b/NS,end=(b+limit)/NS,n=c,slots=ss,
                 debt=c-ss,remote=r['first'].between(a,b+limit).sum())]
    assert best[-1]==sum(x['debt'] for x in path[-1])<=optimum(l,limit)
    return path[-1]

def waiting(full):
    """Use the overlap of ALL intervals of known duration inside [ready,first]."""
    q=full[full.local==1].sort_values('ttft',ascending=False)
    core=[]
    for row in q.itertuples():
        left=row.first-row.wait
        right=row.ready+row.wait
        rec=dict(arm=row.arm,request=row.request,D=row.D,top81=int(row.top81),
            ttft=row.ttft/NS,wait=row.wait/NS,passes=row.passes,left_ns=left,right_ns=right,
            guaranteed_s=max(0,right-left)/NS,positions=row.positions)
        for trim in [0,100,500]:
            # Inclusion is tested using both ends in one client clock, never by comparing clocks.
            ax=(full.ready.to_numpy()>left+trim*10**6)&(full.end.to_numpy()<right-trim*10**6)
            for tag,sel in [('same',full.D.to_numpy()==row.D),('other',full.D.to_numpy()!=row.D)]:
                for kind,value in [('remote',0),('local',1)]:
                    rec[f'{tag}_{kind}_{trim}']=int(np.sum(ax&sel&(full.local.to_numpy()==value)))
        core.append(rec)
    return core

def cutpoint(groups,limit_misses):
    lo=-1;hi=60*NS
    while hi-lo>1:
        h=(lo+hi)//2
        if sum(optimum(x,h) for x in groups)<=limit_misses:hi=h
        else:lo=h
    return hi/NS

def verify(d,out):
    g=pd.read_csv(out/'c09_grid.csv')
    for (arm,h),q in g.groupby(['arm','spacing']):
        z=d[d.arm==arm];l=z[z.local==1]
        prev=-1
        for v in q.itertuples():
            a=round(v.begin*NS);b=round(v.last_arrival*NS);end=round(v.end*NS)
            assert a>prev and end-b==round(v.limit*NS)
            assert l.ready.between(a,b).sum()==v.n
            assert l['first'].between(a,end).sum()==v.slots
            assert z[z.local==0]['first'].between(a,end).sum()==v.remote
            assert v.n-v.slots==v.debt and v.debt>0
            prev=end

def main(out):
    d=pd.read_csv(out/'c09_clock.csv')
    d['ttft']=d['first']-d.ready
    d['top81']=d.groupby('arm').ttft.rank(ascending=False,method='first')<=81
    core=[];gridout=[];match=[];cert=[];threshold=[];sens=[]
    for arm,x in d.groupby('arm'):
        l=x[x.local==1];r=x[x.local==0]
        assert len(x)==8064 and not x.request.duplicated().any()
        assert len(l)==(1340 if arm=='choice-12p5' else 1339)
        limit=2300000000 if arm=='choice-12p5' else 2140000000
        print(arm,len(x)*2,x.end.max()/NS,len(x)*2*NS/x.end.max(),'local',len(l))
        core.extend(waiting(x))
        for n in [1000,500,250,100,10]:
            for item in grid(l,r,limit,n*10**6):
                gridout.append(dict(arm=arm,limit=limit/NS,spacing=n/1000,**item))
        for error in [0,5,25,50,100,150,250,300,325,400,500]:
            wiggle=error*10**6
            res=independent(l,limit,wiggle,wiggle)
            sens.append(dict(arm=arm,limit=limit/NS,each_end_ms=error,windows=len(res),
                n=sum(i['n'] for i in res),slots=sum(i['slots'] for i in res),min_miss=sum(i['debt'] for i in res)))
            for item in res:cert.append(dict(arm=arm,limit=limit/NS,each_end_ms=error,**item))
        per=[a for _,a in l.groupby('D')]
        all_groups=[a for _,a in x.groupby('D')]
        for t in sorted(set([1500,1700,1730,1900,2000,2100,2140,2150,2200,2250,2300,2500,2700,3000,4000,4600])):
            th=t*10**6;ks=optimum(l,th)
            remote=(r.ttft>th).sum()
            local=(l.ttft>th).sum()
            separated=sum(optimum(y,th) for y in per)
            assert ks<=separated<=local
            match.append(dict(arm=arm,limit=t/1000,reference=int(th==limit),local=local,remote=remote,
                feasible99=len(x)//100,separate_local_min=separated,pooled_local_min=ks,
                if_remote_fixed=ks+remote,replacements_any_remote=max(0,ks-len(x)//100),
                replacements_if_fixed=max(0,ks+remote-len(x)//100),
                exchange_all_perD=sum(optimum(y,th) for y in all_groups),exchange_all=optimum(x,th)))
        for label,parts in [('separate',per),('pooled',[l])]:
            for nmiss in [0,8,40,80,403]:
                threshold.append(dict(arm=arm,scope=label,max_late_local=nmiss,threshold_s=cutpoint(parts,nmiss)))
    for name,data in [('core',core),('slots',match),('cert',cert),('grid',gridout),('threshold',threshold),('margin',sens)]:
        write(data,out,'c09_'+name)
    verify(d,out)
    print(pd.DataFrame(match).query('reference==1').to_string(index=False))
    print(pd.DataFrame(core).query('top81==1').groupby('arm')[['wait','passes','same_remote_0','other_local_0']].agg(['min','median','max','size']))
if __name__=='__main__':
    if len(sys.argv)>2:make(Path(sys.argv[1]),Path(sys.argv[2]))
    main(Path(sys.argv[-1]))