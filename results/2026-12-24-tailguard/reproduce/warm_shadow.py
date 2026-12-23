"""Scan one unchanged schedule at many instants with no deletes on client return.
Validate a recency page ledger independently, and budget for an optional extra
3-block input endpoint at the destination before the first decode step.
Neither model changes route nor allocates any work for the hypothetical action.
"""
from pathlib import Path
from collections import defaultdict,OrderedDict
import sys,numpy as np,pandas as pd
from warm_room import *
DELAY=[0,.1,.5,1,2,4,8,12,16,20,30,45,60,'post','queue']
def ledger(g,v,mode='page',cap=172,pad=0):
    events=[]
    q={r.id:r for r in v.itertuples()}
    for f in g.itertuples():
        for t,k in [(f.queued_ns,3),(f.ready_ns,4),(f.finish_ns,0)]:
            events.append((t,k,f.id,'',f))
        if f.id in q:
            r=q[f.id]
            for h in DELAY:
                events.append((release(r,h,r.enqueue),2,f.id,str(h),f))
    slots=0;busy=0;res=0;hist=OrderedDict();snap=OrderedDict();ends={};obs=[]
    made=0;dropped=0
    for tm,action,id,h,f in sorted(events):
        s=f.session
        if action==2:
            # Read only. No release until this request actually enters D.
            n=hist.get(s,0)
            w=q[id]
            assert f.prev==ends[s]
            first=0<=f.prev<=min(f.W,f.prefix_tokens)
            full=(n>0 and mode!='page' and first)
            useful=(min(n,w.adj) if mode=='page' else w.adj*int(full))
            short=f.W-f.prev+1 if first else f.W+1
            # Conditional room for ONE continued input while other idle entries
            # remain reclaimable. The new allocation already includes its
            # prior history. No assumption of simultaneous admissions.
            head=cap-busy-3*len(snap)-f.minblocks
            obs.append(dict(id=id,mode=mode,capacity=cap,pad=pad,delay=h,previous=w.previous,adj=w.adj,
                           useful=useful,held=n,full=full,continuous=first,new_input=short,
                           busy=busy,active=slots,checkpoints=len(snap),remaining=head,
                           enough=bool(full and head>=3 and slots<16),wire=f.wire_B,
                           local_base=f.base,preserve=res,age_s=(tm-w.prev_finish)/NS))
        elif action==3:
            res-=hist.pop(s,0)
            slots+=1;busy+=f.minblocks+pad
            assert slots<=16 and busy<=cap
        elif action==4:
            if mode=='snap':
                made+=1;snap[s]=3;res+=3
        elif action==0:
            slots-=1;busy-=f.minblocks+pad
            assert s not in hist
            if mode=='page':
                hist[s]=f.floor
            elif mode=='late':
                hist[s]=f.minblocks
            elif mode=='snap':
                saved=snap.pop(s,0);res-=saved
                hist[s]=f.minblocks if saved else 0
            else:raise ValueError(mode)
            res+=hist[s]
            ends[s]=f.W
        else:raise AssertionError(action)
        # Inactive histories before active 3-block copies. Discard tails
        # first for page mode. Exact-state mode retains all or nothing.
        while busy+res>cap:
            if hist:
                s0=next(iter(hist))
                amount=min(busy+res-cap,hist[s0]) if mode=='page' else hist[s0]
                hist[s0]-=amount;res-=amount
                if hist[s0]==0:hist.pop(s0)
            else:
                k,u=snap.popitem(last=False)
                res-=u;dropped+=1
        assert res==sum(hist.values())+sum(snap.values()) and busy>=0 and res>=0
    assert slots==0 and busy==0
    return pd.DataFrame(obs),made,dropped

def independent_pages(g,v,df,cap=CAP):
    # For an older completed prompt, any later completion makes all of its
    # own full pages more recent, and each still-active request consumes its
    # working space. A re-enqueue discards that session's preceding tail.
    # Recompute its position in the ordered stack independently.
    g=g.sort_values('finish_ns')
    idx=g.set_index('id')
    for z in v.itertuples():
        a=z.prev_finish
        f=idx.loc[z.previous]
        times=set([a,z.submit,z.post,z.enqueue])
        times.update(g.queued_ns[(g.queued_ns>a)&(g.queued_ns<z.enqueue)].to_list())
        times.update(g.finish_ns[(g.finish_ns>a)&(g.finish_ns<z.enqueue)].to_list())
        h=f.floor;start=g.queued_ns.values;stop=g.finish_ns.values
        units=g.minblocks.to_numpy();free=g.floor.to_numpy()
        # Snapshot BEFORE an admission at t. Also evaluate the load right
        # after each intervening event, which could have evicted pages.
        observed=defaultdict(list)
        for d in DELAY:
            ts=release(z,d,z.enqueue);observed[ts].append(str(d));times.add(ts)
        gs=g.session.to_numpy()
        for t in sorted(times):
            newly={}
            for i in np.nonzero((start<t)&(start>a))[0]:
                if gs[i] not in newly or start[i]>start[newly[gs[i]]]:
                    newly[gs[i]]=i
            for i in np.nonzero((stop>a)&(stop<=t)&(start<=a))[0]:
                if gs[i] not in newly:newly[gs[i]]=i
            active=(start<t)&(stop>t)
            extra=sum(free[i] for s,i in newly.items() if stop[i]<=t)
            h=min(h,max(0,cap-units[active].sum()-extra))
            for d in observed[t]:
                assert df.loc[(z.id,d),'held']==h,(z.id,d,t,h,df.loc[(z.id,d),'held'])
            if a<t<z.enqueue and t in start:
                # additional active allocation, net of its old session
                prev=0
                for i in np.where(start==t)[0]:
                    old=newly.get(gs[i])
                    if old is not None and stop[old]<=t:prev+=free[old]
                h=min(h,max(0,cap-units[active].sum()-extra-units[start==t].sum()+prev))

def main(out):
    j,x=data(out);detail=[];touch=[];summary=[]
    for k,g,v in collect(j,x):
        labels=dict(zip(K,k))
        for mode,cap,pad in [('page',172,0),('snap',172,0),('late',172,0),('snap',172,1),('snap',200,0),('snap',256,0)]:
            if (g.minblocks+pad).max()>cap:continue
            try:m,a,b=ledger(g,v,mode,cap,pad)
            except AssertionError:
                if pad and cap==172:raise
                raise
            if mode=='page':independent_pages(g,v,m.set_index(['id','delay']))
            touch.append(labels|dict(mode=mode,cap=cap,pad=pad,copies=a,lost=b))
            if cap==CAP and not pad:detail.append(m.assign(**labels))
            for h,q in m[m.adj>0].groupby('delay',sort=False):
                r=q[q.enough]
                summary.append(labels|dict(mode=mode,cap=cap,pad=pad,delay=h,n=len(q),pages=q.adj.sum(),
                   retained=q.useful.sum(),held_all=(q.adj==q.useful).sum(),continuous=q.continuous.sum(),
                   full=q.full.sum(),room=q.enough.sum(),in512=(r.new_input<=512).sum(),in2048=(r.new_input<=2048).sum(),
                   empty=(r.active==0).sum(),one=(r.active==1).sum(),two=(r.active>=2).sum(),
                   work=r.new_input.sum(),front_B=r.wire.sum(),
                   small_work=r.loc[r.new_input<=512,'new_input'].sum(),small_wire_B=r.loc[r.new_input<=512,'wire'].sum()))
    detail=pd.concat(detail,ignore_index=True)
    write(detail,out,'warm_shadow')
    write(touch,out,'warm_snapshots')
    q=pd.DataFrame(summary).groupby(['series','arm','mode','cap','pad','delay'],sort=False).sum(numeric_only=True).reset_index()
    q['fraction']=q.retained/q.pages
    write(q,out,'warm_shadow_total')
    print(q.query('series=="pilot" & arm=="A" & cap==172 & pad==0 & delay in ["0","1","4","8","post","queue"]').round(3).to_string(index=False))
if __name__=='__main__':main(Path(sys.argv[1]))
