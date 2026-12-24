"""Source completion vs. delivery to main decode. Conditional work, not wall time.
Run: python -B relay_return.py OUT
Uses only prompt lengths and LCP positions. pool[0] is the one real warm-up turn.
"""
from dataclasses import dataclass
from pathlib import Path
from collections import Counter
from functools import lru_cache
import itertools, sys
import pandas as pd
import numpy as np
from audit import write, STATE, PAGE, ATT
import placement as p

@dataclass(frozen=True)
class Req:
    id:str
    sess:str
    i:int
    W:int
    hit:float
    links:tuple
    base:int
    cost:int
    out:int
    stable:bool
    hist_max:int
    last:bool
    def md(self,seen):
        # links[j] is common Attention coverage with previous turn j. Use
        # precomputed per-prior sizes. No route decision uses future matches.
        h=max(self.links[j] for j in seen)
        return h[0], -h[1]

def inputs(out):
    sess=p.load(out)
    obs=pd.read_csv(out/'action_jobs.csv')
    labels={'plan':None,'trim':None}
    for (s,a),g in obs.groupby(['series','arm']):
        labels[s+a]=set(g.id)
    for key,ids in labels.items():
        tasks={}
        for s,allrows in sess.items():
            take=[q for q in allrows if ((key=='plan') or (key=='trim' and not q.row.end17)
                              or (ids and q.row.id in ids))]
            assert all(x.k==j+1 for j,x in enumerate(take))
            if take: tasks[s]=take
        assert sum(len(q) for q in tasks.values())==(len(ids) if ids else 1661-(key=='trim')*14)
        yield key,tasks,obs[obs.series+obs.arm==key].copy()

def records(tasks,style):
    base=0
    for s,g in tasks.items():
        req=[]
        for t in g:
            r=t.row
            # Here both scores refer to shareable *attention*, only
            # complete pages in the page profile. "slice" additionally
            # permits exact partial-page transfer and endpoint reuse.
            if style=='page':
                h=tuple(y//PAGE*PAGE for y in t.cuts)
            else:
                assert style=='slice'
                h=t.cuts
            links=tuple((v,-p.transfer(r.W,v,min(v,z),style,allow_noop=style!='page'))
                         for v,z in zip(h,t.exact))
            hp,mn=max(links)
            assert -mn==min(-z for v,z in links)
            if style=='page': assert -mn==r.wire
            req.append(Req(r.id,s,t.k,r.W,hp/(r.W+1),links,-mn,r.target_tokens-1,
                         r.target_tokens,r.stable,hp,t.k==len(g)))
        yield req

def replay(data,score='p',H=.85,cap=10**9,period=0,mask=None,force_last=False,keep=False):
    # Each selected call may emit up to cap additional tokens after its
    # free first token. A long call has to pay for a transfer AND the trial.
    # period k sends a checkpoint even if the kth local call has finished.
    # Treat those checkpoints as available by next call (optimistic).
    n=out=want=trial=local=send=sent=base=avoid=repay=md_new=chain_n=run_max=run=0
    new_candidate=new_trial=max_load=repay_n=lag_n=tail_n=tail_cost=max_repay=0
    localcost=zeros=lasts=periodic=long_n=catchup=0
    rr=[]
    for chain in data:
        seen=[0]
        run=0
        active=False
        for q in chain:
            h,w=q.md(seen)
            assert w>=q.base and h<=q.hist_max
            ph=q.hit
            mh=h/(q.W+1)
            # Forced sets and force_last are post-hoc diagnostics only.
            if mask is None:
                req=(ph if score=='p' else mh)<H
            else:
                req=q.id in mask
            paid=min(cap,q.cost) if req else 0
            done=req and q.cost<=cap
            sync=done and (bool(period and run+1>=period) or (force_last and q.last))
            skip=done and not sync
            if req and not done:long_n+=1;catchup+=paid
            u=w if not skip else 0
            if req:want+=1;trial+=paid
            n+=1;out+=q.out
            if done:local+=1;localcost+=paid
            if req and ph>=H and mask is None:new_candidate+=1;new_trial+=paid
            if mh<ph:lag_n+=1
            if skip:
                avoid+=q.base;run+=1;run_max=max(run_max,run);active=True
                if q.last:tail_n+=1;tail_cost+=q.base
            else:
                run=0;seen.append(q.i);send+=1
                if sync:periodic+=1
                repay+=w-q.base;max_repay=max(max_repay,w-q.base)
                repay_n+=int(w>q.base)
            base+=q.base
            sent+=u
            if u>max_load:max_load=u
            if keep:rr.append(dict(id=q.id,session=q.sess,step=q.i,base_B=q.base,md_need_B=w,
                p_score=ph,md_score=mh,attempt=int(req),generated=paid,local=int(done),
                forced=int(sync),skip=int(skip),actual_B=u,delta_B=q.base-u,is_last=int(q.last)))
        chain_n+=active
    assert base-sent==avoid-repay and sent<=base
    z=dict(n=n,output=out,attempt=want,extra_attempt=new_candidate,extra_tokens=new_trial,
           src_tokens=trial,src_frac=trial/out,src_done=local,src_end_tokens=localcost,
           trial_long=long_n,trial_tokens=catchup,sync=periodic,skip=n-send,chains=chain_n,
           lagged=lag_n,unpaid_chains=tail_n,max_skips=run_max,base_B=base,wire_B=sent,gross_B=avoid,
           recoup_B=repay,recoup_n=repay_n,max_recoup_B=max_repay,net_B=base-sent,save=1-sent/base,
           largest_B=max_load,tail_B=tail_cost)
    return z,rr

def main():
    out=Path(sys.argv[1])
    agg=[];anchor=[];detail=[];selected=[]
    allchains={style:list(records(p.load(out),style)) for style in ["page","slice"]}
    for label,tasks,obs in inputs(out):
        for style in ['page','slice']:
            data=list(records(tasks,style))
            B=replay(data,cap=0)[0]['base_B']
            if style=='page' and len(obs):
                assert B==obs.wire.sum()
            for h in [.5,.7,.8,.85,.9,.95,.98]:
                for how,k in [('p',0),('md',0),('md',2),('md',4)]:
                    for cap in [16,32,48,64,96,128,192,256,10**9]:
                        head=dict(sample=label,style=style,H=h,by=how,period=k,
                                  cap=cap if cap<10**9 else -1)
                        store=label in ('pilotB','trim') and style=='page' and h in (.5,.85) and cap in (64,10**9) and k in (0,2)
                        z,rr=replay(data,score=how,H=h,cap=cap,period=k,keep=store)
                        agg.append(head|z)
                        if store:detail.extend(head|r for r in rr)
            if not len(obs):continue
            for maskname,qmask in [
                ('low30',obs.low),
                ('low30_25ms',obs.low & ((obs.L-1)*25*10**6<=obs.ready-obs.p)),
                ('all_25ms',(obs.L-1)*25*10**6<=obs.ready-obs.p),
                ('low30_1G',obs.low & ((obs.L-1)*25*10**6<=obs.wire*8)),
                ('low30_5G',obs.low & ((obs.L-1)*25*10**6<=obs.wire*8/5)),
            ]:
                ids=set(obs[qmask].id)
                for k,last in [(0,False),(2,False),(4,False),(0,True)]:
                    head=dict(sample=label,style=style,mask=maskname,period=k,flush=int(last))
                    z,rr=replay(data,mask=ids,period=k,force_last=last,keep=True)
                    anchor.append(head|z)
                    if not k and not last:selected.extend(head|r for r in rr)
                # Continue with all remaining turns forced to MD, requiring
                # exactly the remaining prompts, no new source completions.
                z,rr=replay(allchains[style],mask=ids,keep=True)
                extension=[u for u in rr if u['id'] not in set(obs.id)]
                assert all(not v['skip'] for v in extension)
                ext=sum(-u['delta_B'] for u in extension)
                r0=next(t for t in anchor if t['sample']==label and t['style']==style and t['mask']==maskname and not (t['period'] or t['flush']))
                assert r0['net_B']-ext==z['net_B']
                r0.update(future_B=ext,net_after_B=z['net_B'],future_n=sum(v['delta_B']<0 for v in extension))
    write(agg,out,'relay_routing');write(anchor,out,'relay_anchors')
    write(selected,out,'relay_ids');write(detail,out,'relay_feedback')
    print('routing',len(agg),'anchors',len(anchor),'rows',len(detail),len(selected))
if __name__=='__main__':
    main()
