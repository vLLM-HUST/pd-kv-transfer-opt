"""Fixed-record tests for preserving *attention pages only* between adjacent turns.
No deciding which route executes or when a successor can start from retained pages.
Two exact solvers and a causal LRU shadow; no new hardware or wall-clock claims.
"""
from pathlib import Path
from heapq import heappop,heappush
from collections import defaultdict,OrderedDict
from dataclasses import dataclass
import pandas as pd,numpy as np,sys
from scipy.optimize import linprog
from scipy.sparse import csc_matrix
from warm_window import K,J,CAP,ATT,PAGE,write
NS=10**9

def data(out):
    x=pd.read_csv(out/'warm_path.csv')
    j=pd.read_csv(out/'inflight_jobs.csv')
    b=pd.read_csv(out/'plan.csv')
    j=j.join(b.set_index('id')[['session','turn','W','base','prev','prefix_tokens','exact']],on='id')
    r=pd.read_csv(out/'inflight_ranks.csv')
    j=j.join(r.groupby(J).queued_ns.max().rename('both'),on=J)
    j['floor']=j.W//PAGE
    j['minblocks']=(j.W+PAGE-1)//PAGE+3
    j['maxblocks']=(j.W+j.out+PAGE-1)//PAGE+3
    j['advance']=j.W-j['prev']
    return j,x

def collect(j,x):
    for k,y in j.groupby(K):
        v=x[(x.series==k[0])&(x.arm==k[1])&(x.decode==k[2])]
        assert len(v)==len(y)-y.session.nunique()
        yield k,y,v

def release(t,delay,end):
    if delay=='queue':return end
    if delay=='post':return t.post
    return min(t.submit+int(delay*NS),end)
def clock(g,v,delay,mode='recorded',cap=CAP):
    # The "late" cases charge a subset of the active lifetime and end the
    # reservation before actual reuse. They relax the schedule constraints.
    # In "recorded", start earlier and charge all prompt blocks.
    a,e,b={
        'recorded':('queued_ns','finish_ns','minblocks'),
        'late':('both','last_item_ns','minblocks'),
        'pages':('both','last_item_ns','floor'),
        'growing':('queued_ns','finish_ns','maxblocks'),
    }[mode]
    changes=defaultdict(int)
    for f in g.itertuples():
        changes[getattr(f,a)]-=getattr(f,b);changes[getattr(f,e)]+=getattr(f,b)
    starts={};space={};labels={};spans={}
    for z in v.itertuples():
        if not z.adj:continue
        st=z.prev_finish
        en=release(z,delay,z.enqueue)
        assert st<en
        changes[st]+=0;changes[en]+=0
        starts.setdefault(st,[]).append((en,z.id,z.adj))
        labels[z.id]=z.adj;spans[z.id]=(st,en)
    r=cap
    for t in sorted(changes):
        r+=changes[t]
        if r<0:raise ValueError((mode,cap,t,r))
        space[t]=r
    assert r==cap
    return space,starts,labels,spans

def greedy(args):
    space,starts,labels,spans=args
    keep=labels.copy();h=[];peaks=0;want=0
    end=defaultdict(list)
    n=0;clash=0
    for t,c in space.items():
        for k in end[t]:
            n-=keep[k];want-=labels[k]
        for e,k,u in starts.get(t,[]):
            heappush(h,(-e,k));end[e].append(k)
            n+=u;want+=u
        peaks=max(peaks,CAP-c+want)
        if want>c:clash+=1
        while n>c:
            # Each independent page has unit reward. Drop latest-ending
            # overlapping pages first, keeping the earlier-ending pages.
            q,k=heappop(h)
            assert -q>t
            a=min(n-c,keep[k]);keep[k]-=a;n-=a
            if keep[k]:heappush(h,(q,k))
        assert n>=0
    assert n==0
    return keep,peaks,clash
def lp(args,whole=False):
    space,starts,labels,spans=args
    nums=np.array(list(labels.values()),float)
    tm=np.array(list(space))
    windows=np.array(list(spans.values()))
    A=(tm[:,None]>=windows[:,0])&(tm[:,None]<windows[:,1])
    b=np.array(list(space.values()))
    if whole:
        M=csc_matrix(A*nums)
        r=linprog(-nums,A_ub=M,b_ub=b,bounds=(0,1),method='highs',integrality=1,options={'mip_rel_gap':0.0})
        assert r.success and r.mip_gap<1e-7
        out=np.rint(r.x).astype(int)*nums
    else:
        r=linprog(-np.ones(len(nums)),A_ub=csc_matrix(A.astype(float)),b_ub=b,
                  bounds=np.column_stack((np.zeros(len(nums)),nums)),method='highs')
        assert r.success
        out=np.rint(r.x).astype(int)
    assert max(abs(r.fun+out.sum()),max(A@out-b))<1e-6
    return int(out.sum())
def recent(g,v,delay='queue',cap=CAP):
    # No retention of out-of-date history. The newest completed prompt sets
    # a page budget regardless of whether the trace will issue a next turn.
    # For finite delay, check the pages at min(submit+delta, D queue).
    stream=defaultdict(list)
    nexts=dict(zip(v.id,v.adj))
    for f in g.itertuples():
        stream[int(f.finish_ns)].append((0,f.session,f))
        stream[int(f.queued_ns)].append((2,f.session,f))
        if f.id in nexts:
            q=f.queued_ns if delay=='queue' else f.post_ns if delay=='post' else min(f.submit_ns+int(delay*NS),f.queued_ns)
            stream[int(q)].append((1,f.session,f))
    keep=OrderedDict();n=0;ret={};busy=0;evicted=0
    for tm,h in sorted(stream.items()):
        for event,s,f in sorted(h,key=lambda x:(x[0],x[1])):
            if event==0:
                busy-=f.minblocks
                assert s not in keep
                n+=f.floor;keep[s]=f.floor
            elif event==1:
                z=keep.pop(s,0);n-=z
                ret[f.id]=min(z,nexts[f.id])
            else:
                busy+=f.minblocks
            while busy+n>cap:
                k=next(iter(keep))
                miss=min(keep[k],busy+n-cap)
                keep[k]-=miss;n-=miss;evicted+=miss
                if keep[k]==0:keep.pop(k)
            assert 0<=busy<=cap and 0<=n<=cap
    assert not busy and len(ret)==len(v)
    return ret

def evaluate(out):
    j,x=data(out)
    results=[];detail=[]
    for k,g,v in collect(j,x):
        identity=dict(zip(K,k))
        for delay in [0,.1,.5,1,2,4,8,12,16,20,30,45,60,'post','queue']:
            for mode in ('recorded','pages','late','growing'):
                # Only vary occupancy at the two endpoint tests.
                if mode!='recorded' and delay not in (0,'post','queue'):continue
                values=clock(g,v,delay,mode)
                q,pk,clash=greedy(values)
                n=sum(q.values())
                assert lp(values)==n
                row=identity|dict(delay=str(delay),mode=mode,total=sum(values[2].values()),upper=n,
                                  peak=pk,violations=clash)
                if delay in (0,'post','queue'):
                    row['whole_pages']=lp(values,True)
                    assert row['whole_pages']<=n
                if mode=='recorded':
                    online=recent(g,v,delay)
                    row['recent']=sum(online.values())
                    assert row['recent']<=n
                    row['complete']=sum(r.adj>0 and online[r.id]==r.adj for r in v.itertuples())
                    for r in v.itertuples():
                        detail.append(identity|dict(id=r.id,delay=str(delay),adj=r.adj,online=online[r.id],selected=q.get(r.id,0)))
                results.append(row)
    results=pd.DataFrame(results);detail=pd.DataFrame(detail)
    write(results,out,'warm_limits')
    write(detail,out,'warm_retain')
    by=results.groupby(['series','arm','delay','mode'],sort=False)
    agg=by[['total','upper','recent','whole_pages','complete']].sum(min_count=1)
    agg['peak']=by.peak.max()
    agg['max_pct']=100*agg.upper/agg.total
    agg['recent_pct']=100*agg.recent/agg.total
    agg['max_GB']=agg.upper*(2*ATT)/1e9
    agg['recent_GB']=agg.recent*(2*ATT)/1e9
    agg=agg.reset_index()
    write(agg,out,'warm_limits_total')
    print(agg.query('series=="pilot" and arm=="A"').round(2).to_string(index=False),flush=True)
if __name__=='__main__':evaluate(Path(sys.argv[1]))
