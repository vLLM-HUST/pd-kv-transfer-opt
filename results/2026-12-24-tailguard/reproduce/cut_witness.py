"""Constructive offline certificates for two-site demand, plus causal replay checks.
Duration is never inferred by this file. Arrival order is fixed per conversation only.
python -B cut_witness.py OUT [--quick]
"""
from pathlib import Path
import numpy as np,pandas as pd,sys,math,itertools
from dataclasses import dataclass
from scipy.optimize import milp,LinearConstraint,Bounds
from audit import write,STATE,PAGE,ATT
from eight_history import build
BYTE=2*ATT//PAGE;FIX=STATE//BYTE
TAGS=['pilotA','pilotB','plan','trim','validTrim','validClean']
@dataclass
class Chain:
    tag:str
    group:int
    g:pd.DataFrame
    w:np.ndarray
    cut:np.ndarray
    exact:np.ndarray
    grid:np.ndarray
    u:np.ndarray
    y:np.ndarray
    @property
    def n(self):return len(self.w)-1
    @property
    def output(self):return int(self.y.sum())
    @property
    def work(self):return int(self.u.sum())
    @property
    def name(self):return self.g.session.iat[0]
    def bytes(self,i,h,k=1):
        return int(STATE+BYTE*k*((self.w[i]+k-1)//k-h//k))
    def opt(self,i,allowed):
        return int(max(self.cut[i,t] for t in allowed))
    def resume(self,i,heads,grids):
        return int(max(max((self.exact[i,t] for t in heads),default=0),max((self.grid[i,t] for t in grids),default=0)))
    def union(self,indices):
        # Union of input state positions without charging for the initial seed.
        hist=[0];s=0
        for i in sorted(indices):
            s+=self.w[i]-self.opt(i,hist);hist.append(i)
        return int(s)
def loadchains(out):
    x=pd.read_csv(out/'eight_steps.csv')
    raw=pd.read_csv(out/'views.csv').rename(columns={'original_lcp':'prefix_tokens'})
    raw['prompt_tokens']=raw.actual
    table={s:build(g) for s,g in raw.groupby('session')}
    results={}
    for tag in TAGS:
        v=x[x.cohort==('formal' if tag in ('trim','plan') else 'valid' if tag.startswith('valid') else tag)].copy()
        if tag in ('validTrim','validClean','trim'):v=v[~v.end17]
        if tag=='validClean':v=v[v.gid>0]
        chains=[]
        for j,g in v.groupby((v.i==0).cumsum()):
            if len(g)<2:continue
            g=g.reset_index(drop=True)
            assert g.session.nunique()==1 and np.array_equal(g.i,np.arange(len(g)))
            w=g.W.to_numpy();y=g.target_tokens.to_numpy(dtype=np.int64,copy=True);y[0]=0
            h=table[g.session.iat[0]][np.ix_(g.turn.values,g.turn.values)]
            c=np.minimum(np.minimum(h,w[:,None]),w[None,:])
            # Verify that a previous generated output never extends reusable input beyond its W.
            assert np.array_equal(np.minimum(h,w[:,None]),c)
            assert (c==c.T).all()
            u=(w-np.tril(c,-1).max(1));u[0]=0
            t=Chain(tag,len(chains),g,w,c,np.where(c==w[None,:],c,0),c//PAGE*PAGE,u,y)
            assert np.array_equal(w[1:]-u[1:],g.oracle_att.values[1:])
            assert t.work==t.union(range(1,t.n+1))
            chains.append(t)
        results[tag]=chains
    return results

def options(ch):
    """Options within one chain: wholly A, wholly B, or a single B to A handoff at i.
    A and B have W0 only, including its endpoint and grids. A can reuse the received
    endpoint at Wi but receives no unconstructed interior recurrent checkpoint.
    All transmitted Attention starts at a seed prefix consistent with B's restore.
    """
    n=ch.n;w=ch.w;y=ch.y.cumsum()
    first=ch.resume
    local0=w-np.tril(np.maximum(ch.exact,ch.grid),-1).max(1)
    local0[0]=0
    p=local0.cumsum()
    common=dict(tag=ch.tag,s=ch.name,chain=ch.group,seed=ch.g.id.iat[0],N=n,U=ch.work,O=ch.output)
    for r in [-1,0]+list(range(1,n+1)):
        site='B' if r==-1 else 'A' if not r else 'X'
        values=dict(cut=r,mode=site,cross_id=ch.g.id.iat[r] if r>0 else '-')
        if r<=0:
            yield dict(**common,**values,near=int(p[-1])*(r==0),far=int(p[-1])*(r==-1),far_out=int(y[-1])*(r==-1),
              tasks_far=n*(r==-1),k=0,hit=0,raw_B=0,lane_B=0,page_B=0,first_history_B=0)
            continue
        a=0
        if r<n:
            # Receipts and zero-length repeats cannot mint new interior states.
            # z[j] is updated only by a real (start, end] traversal in the A-side engine.
            z=np.maximum(np.maximum(ch.exact[:,0],ch.grid[:,0]),ch.exact[:,r])
            for i in range(r+1,n+1):
                begin=z[i]
                a+=int(w[i]-begin)
                if i==n:break
                f=ch.grid[i+1:,i];tail=z[i+1:]
                np.maximum(tail,np.maximum(ch.exact[i+1:,i],np.where(f>begin,f,0)),out=tail)
        # If branch history differs inside a page, retransmit from the last seed
        # checkpoint, not a byte match beyond the verified recovery point.
        h=first(r,[0],[0])
        yield dict(**common,**values,near=a,far=int(p[r]),far_out=int(y[r-1]),tasks_far=r-1,k=1,hit=h,
            raw_B=ch.bytes(r,h),lane_B=ch.bytes(r,h,128),page_B=ch.bytes(r,h,PAGE),
            first_history_B=BYTE*h+(STATE if h else 0))

def replay(ch,acts,record=False,codec='valid'):
    # Causal version accounting. A=near, B=other site, X=B prefills and sends to A.
    held=[{0},{0}];direct=[];tot=[0,0]
    y=0;k=0;z=0;w=0;p=0
    read=[0,0];area=[0,0];peak=0
    # All crossed *finished input* checkpoints are accessible at the receiving site.
    # Grid checkpoints belong only to the actual executor's traversed interval.
    effective=[[(0,0)],[(0,0)]]
    rem=[];netid=0
    for i in range(1,ch.n+1):
        miss=[];grid=[];att=[];full=[]
        for s in [0,1]:
            a=max(ch.cut[i,t] for t in held[s])
            b=max(ch.exact[i,t] for t in held[s])
            c=max((ch.grid[i,t] for t,st in effective[s] if ch.grid[i,t]>st),default=0)
            assert max(b,c)<=a
            att.append(int(a));grid.append(int(c));full.append(int(max(b,c)))
            miss.append(int(ch.w[i])-full[-1])
        mode=acts(i,miss,att,full) if callable(acts) else acts[i-1]
        assert mode in ('A','B','X')
        dst=int(mode=='B');src=int(mode!='A')
        # Cost includes input tokens at source. Crossing covers the full remaining prompt.
        cost=miss[src]
        st=full[src]
        t=int(ch.w[i]);out=int(ch.y[i])
        tot[src]+=cost
        read[src]+=st*BYTE+int(st>0)*STATE
        area[src]+=cost*(t+st+1)//2
        y+=out*dst;k+=mode=='X'
        if src:netid+=4*(t+1+out*dst)
        hit=0;raw=lane=pages=0
        if mode=='X':
            # Use only an established common edition of an old seed/history.
            if codec=='valid':hit=int(max(ch.resume(i,[0],[0]),max((ch.exact[i,j] for j in held[0]&held[1]),default=0)))
            elif codec=='att':hit=att[0]
            elif codec=='aligned':hit=int(max(att[0]//PAGE*PAGE,max((ch.exact[i,j] for j in held[0]&held[1]),default=0)))
            else:raise ValueError(codec)
            assert hit<=att[0]
            raw=ch.bytes(i,hit);lane=ch.bytes(i,hit,128);pages=ch.bytes(i,hit,PAGE)
            z+=raw;w+=lane;p+=pages;peak=max(peak,lane)
            read[0]+=hit*BYTE
        elif mode=='B':rem.append(i)
        held[src].add(i);held[dst].add(i)
        effective[src].append((i,st))
        if record:
            direct.append(dict(tag=ch.tag,s=ch.name,chain=ch.group,id=ch.g.id.iat[i],i=i,act=mode,W=t,out=out,
              useful=ch.u[i],A=miss[0],B=miss[1],A_ready=full[0],B_ready=full[1],A_att=att[0],B_att=att[1],
              charged=cost,near=(1-src)*cost,far=src*cost,far_out=out*dst,hit=hit,raw_B=raw,lane_B=lane,page_B=pages))
    res=dict(U=ch.work,O=ch.output,near=tot[0],far=tot[1],far_out=y,k=k,tasks_far=len(rem),
             raw_B=z,lane_B=w,page_B=p,peak_B=peak,local_read_B=read[0],far_read_B=read[1],
             near_area=area[0],far_area=area[1],ID_B=netid)
    assert sum(tot)>=ch.work
    return res,direct

def labels(ch,r):
    if r<0:return 'B'*ch.n
    if r==0:return 'A'*ch.n
    return 'B'*(r-1)+'X'+'A'*(ch.n-r)
def verify(chains,g,record=True):
    rows=[];details=[]
    for z in g.itertuples():
        ch=chains[z.chain];seq=labels(ch,z.cut)
        a,b=replay(ch,seq,record=record)
        for f in ['near','far','far_out','k','tasks_far','raw_B','lane_B','page_B','O','U']:
            assert int(a[f])==int(getattr(z,f)),(ch.name,f,z.cut,a[f],getattr(z,f))
        rows.append(a);details+=b
    return pd.DataFrame(rows),details

def pick(z,q=.1,t=.4,over=.45,pay='lane_B',seconds=90):
    ref=z.groupby('chain').first()
    O=int(ref.O.sum());U=int(ref.U.sum())
    a=pd.get_dummies(z.chain).to_numpy(dtype=float).T
    v=np.ones(len(a))
    req=np.array([q*O,over*U,(1-t)*U])
    f=np.concatenate([a,np.array([z.far_out,z.far,z.near])],axis=0)
    cap=np.floor(req+1e-8)
    c=LinearConstraint(f,np.r_[v,[-np.inf]*3],np.r_[v,cap])
    res=milp(z[pay].to_numpy(dtype=float)/BYTE,integrality=1,bounds=Bounds(0,1),
        constraints=c,options={'time_limit':seconds,'mip_rel_gap':0})
    common=dict(tag=z.tag.iat[0],q=q,target=t,far_cap=over,pay=pay,cap_out=int(cap[0]),
      cap_B=int(cap[1]),cap_A=int(cap[2]),status=res.status,lo_B=getattr(res,'mip_dual_bound',None))
    if common['lo_B'] is not None:common['lo_B']*=BYTE
    if res.x is None:return common,None
    g=z[res.x>.5]
    assert len(g)==len(a)==g.chain.nunique() and (np.array([g.far_out.sum(),g.far.sum(),g.near.sum()])<=cap).all()
    return common,g

def main():
    out=Path(sys.argv[1])
    c=loadchains(out)
    params=[(.1,.4,.45)]
    if '--quick' not in sys.argv:params+=[(.1,.42,.45),(.062,.3,.35),(.15,.5,.55),(.1,.5,.55)]
    log=[];plans=[];timeline=[]
    for tag in ['trim','validTrim','validClean','pilotA','pilotB','plan']:
        chains=c[tag]
        v=pd.DataFrame([k for x in chains for k in options(x)])
        print(tag,len(v),len(chains),sum(x.work for x in chains),flush=True)
        for q,t,p in params:
            if tag not in ('trim','validTrim') and (q!=.1 or t!=.4):continue
            z,g=pick(v,q,t,p)
            if g is not None:
                rows,de=verify(chains,g)
                for k,v0 in rows.sum().items():z[k]=int(v0)
                z['peak_B']=int(rows.peak_B.max())
                z.update(reduction=1-z['near']/z['U'],other_p=z['far']/z['U'],other_d=z['far_out']/z['O'])
                plans.append(g.assign(q=q,target=t))
                timeline+=([dict(**r,q=q,target=t) for r in de])
            print(z,flush=True)
            log.append(z)
    write(log,out,'cut_once')
    write(pd.concat(plans,ignore_index=True),out,'cut_choices')
    write(timeline,out,'cut_replay')
if __name__=='__main__':main()