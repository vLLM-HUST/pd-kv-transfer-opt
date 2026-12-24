"""An independent LP on explicit future users of each prefix, not cut_hull's trie.
python -B cut_check.py OUT [--quick]
All data are from the evidence folder. Per-request outputs are used only by the oracle.
"""
import numpy as np,pandas as pd,sys,math,itertools
from scipy.optimize import linprog,milp,Bounds,LinearConstraint
from scipy.sparse import coo_matrix,csr_matrix,vstack,hstack,eye
from pathlib import Path
from cut_witness import loadchains,Chain,BYTE,STATE,ATT,PAGE
from audit import write

def incidence(chains,free='seed',ext=None,ids=None):
    weights=[];rows=[];cols=[];by=[];chain_of=[];outs=[];costs=[];labels=[]
    for ch in chains:
        if ids is not None and ch.group not in ids:continue
        g=ch.g
        start=len(outs)
        if free=='seed':initial=ch.cut[:,0]
        elif free=='prehistory':
            # Free all input prefixes of the same session through this fragment's seed.
            h=ext[ch.name];initial=np.minimum(ch.w,h[g.turn.to_numpy(),:int(g.turn.iat[0])+1].max(1))
        elif free=='universal':
            # Even give both sites every first page, independent of actual cross-session reuse.
            initial=np.maximum(ch.cut[:,0],np.minimum(2048,ch.w))
        elif free=='beyond':
            h=ext[ch.name];initial=np.minimum(ch.w,h[g.turn.to_numpy(),:int(g.turn.iat[0])+1].max(1))
            initial=np.maximum(initial,np.minimum(2048,ch.w))
        else:raise ValueError(free)
        for i in range(1,ch.n+1):
            outs.append(int(ch.y[i]));labels.append(g.id.iat[i]);chain_of.append(ch.group)
            a=ch.cut[i]
            last=int(max(initial[i],a[:i].max()))
            cost=int(ch.w[i])-last;costs.append(cost)
            # If a new edge appeared before, it was not novel. Free seed+side data
            # form a prefix for every path. All users of a genuinely new edge count.
            for t in np.unique(a[i:]):
                if t<=last:continue
                users=np.flatnonzero(a>=t)
                assert users[0]==i
                rows.extend([len(weights)]*len(users));cols.extend((start-1+users).tolist())
                weights.append(int(t-last));by.append(ch.group);last=int(t)
            assert last==ch.w[i]
    n=len(outs);m=len(weights)
    assert sum(weights)==sum(costs)
    # Row (j,k) says the savings variable for an edge <= the selection
    # variable for each incident output. Sparse explicit incidence.
    R=len(rows);I=np.arange(R)
    mat=coo_matrix((np.r_[-np.ones(R),np.ones(R)],
        (np.r_[I,I],np.r_[cols,np.asarray(rows)+n])),shape=(R,n+m)).tocsr()
    return dict(M=mat,w=np.asarray(weights),O=np.asarray(outs),u=np.asarray(costs),
        seg=np.array(chain_of),by=np.array(by),labels=labels,ix=np.array(rows),iy=np.array(cols))

def solve(d,q=.10,bonus=0,exact=False,skip=None,limit=30):
    m=d['M'];w=d['w'];y=d['O'];u=d['u']
    active=np.ones(len(y),dtype=bool) if skip is None else d['seg']!=skip
    if skip is not None:w=w*(d['by']!=skip)
    y=y*active;n=len(y)
    U=int(w.sum());O=int(y.sum());cap=int(round(1e6*q))*O//1_000_000
    W=np.r_[y,w*0];obj=np.r_[active*bonus,w]
    A=vstack([m,csr_matrix(W[None,:])],format='csr')
    b=np.r_[np.zeros(m.shape[0]),cap]
    if exact:
        res=milp(-obj.astype(float),integrality=np.r_[np.ones(n),np.zeros(len(w))],
            bounds=Bounds(0,1),constraints=LinearConstraint(A,-np.inf,b),
            options={'time_limit':limit,'mip_rel_gap':0})
    else:
        res=linprog(-obj,A_ub=A,b_ub=b,bounds=(0,1),method='highs')
    assert res.x is not None and (res.status==0 or exact and res.status==1)
    x=res.x[:n]
    if exact:assert np.abs(x-x.round()).max()<1e-5
    def score(p):
        sel=(x>=p)&active
        used=np.zeros(len(w),dtype=bool)
        used[d['ix'][~sel[d['iy']]]]=True
        return y[sel].sum(),int(w[~used].sum()+bonus*sel.sum()),int(sel.sum()),sel
    low,g1,n1,s1=score(1-1e-7)
    high,g2,n2,s2=score(1e-7)
    assert low<=cap and (exact or high>=cap or abs(res.fun+g1)<1e-4)
    if not exact:
        # Threshold rounding recovers the optimal support points either side
        # of the fractional cap. Check independently, including possible ties.
        levels=np.sort(np.unique(np.round(x,9)))
        last=0;z=0
        for p in levels:
            if p==0:continue
            co,ga,_,_=score(p-5e-10)
            z+=ga*(p-last);last=p
        assert abs(z+res.fun)<1e-2
    total=U+bonus*active.sum()
    return dict(q=q,bonus=bonus,jobs=active.sum(),edges=int((w>0).sum()),positions=U,output=O,cap=cap,
        bound=-res.fun,limit=(-res.fun)/total,whole=bool(exact),solver=res.status,
        lo_out=low,hi_out=high,lo_gain=g1,hi_gain=g2,lo_count=n1,hi_count=n2,lo_share=g1/total,
        feasible_bytes=int((total-g1)*BYTE),
        proved_bound=-res.mip_dual_bound if exact else -res.fun),x

def gap(d,cap_out,allow,fix=3144,integer=False,time=30):
    # Lower bound with a charge for each message that can cover a root-to-prompt path.
    # A local output needs all edges along its path. Every edge not computed locally
    # must be paid for and must be carried by at least one path-covering message.
    # Give the optimizer free caching, ordering, arbitrary choice of a path (even remote)
    # and reuse of any received position on other branches.
    w=d['w'].astype(float);O=d['O'];n=len(O);m=len(w)
    r=d['ix'];s=d['iy'];h=len(r)
    # x=remote output, a=must be available at A, t=imported, b=messages with a given path.
    use=coo_matrix((np.ones(h),(r,s)),shape=(m,n)).tocsr()
    edge=coo_matrix((np.ones(h),(np.arange(h),r)),shape=(h,m)).tocsr()
    own=coo_matrix((np.ones(h),(np.arange(h),s)),shape=(h,n)).tocsr()
    zero=lambda x,y:csr_matrix((x,y))
    I=eye(m)
    A=vstack([hstack([-own,-edge,zero(h,m),zero(h,n)]),
              hstack([zero(m,n),zero(m,m),I,-use]),
              hstack([zero(m,n),-I,I,zero(m,n)]),
              csr_matrix(np.r_[O,np.zeros(m*2+n)][None,:]),
              csr_matrix(np.r_[np.zeros(n),w,-w,np.zeros(n)][None,:])],format='csr')
    b=np.r_[-np.ones(h),np.zeros(2*m),cap_out,allow]
    obj=np.r_[np.zeros(n+m),w,np.full(n,fix)]
    if not integer:
        res=linprog(obj,A_ub=A,b_ub=b,bounds=(0,1),method='highs')
        assert res.status==0
        value=res.fun
    else:
        flags=np.r_[np.ones(n),np.zeros(2*m),np.ones(n)]
        res=milp(obj,integrality=flags,bounds=Bounds(0,1),
          constraints=LinearConstraint(A,-np.inf,b),options={'time_limit':time,'mip_rel_gap':0})
        assert res.status in (0,1)
        value=res.mip_dual_bound
    return dict(fixed=fix,integer=int(integer),status=res.status,positions=value,
                lower_B=value*BYTE,primal_B=res.fun*BYTE)

def main():
    out=Path(sys.argv[1]);chains=loadchains(out)
    ref=pd.read_csv(out/'cut_bound.csv').query("group=='all'")
    from eight_history import build
    raw=pd.read_csv(out/'views.csv').rename(columns={'original_lcp':'prefix_tokens'})
    raw['prompt_tokens']=raw.actual
    ext={s:build(v) for s,v in raw.groupby('session')}
    results=[];drops=[];selected=[];network=[]
    quick='--quick' in sys.argv
    for tag in ('trim','validTrim','validClean','plan','pilotA','pilotB'):
        for seed in ['seed','universal','prehistory','beyond']:
            if seed!='seed' and tag not in ('trim','validTrim','plan'):continue
            d=incidence(chains[tag],seed,ext)
            for q in ([.062,.10,.15] if seed=='seed' else [.10]):
                for b in ([0,3144] if seed=='seed' else [0]):
                    z,x=solve(d,q,b)
                    results.append(dict(tag=tag,history=seed,**z))
                    if seed=='seed':
                        ori=ref[(ref.tag==tag)&(ref.q==q)&(ref['mode']==('tree' if not b else 'transfer'))].iloc[0]
                        assert abs(z['bound']-ori.gain)<.02 and z['positions']==ori.new
                    if q==.1 and b==0:print(tag,seed,z['positions'],round(z['limit'],6),z['lo_gain'],z['hi_gain'],flush=True)
                    if q==.1 and b==0 and seed=='seed' and tag in ('trim','validTrim'):
                        for i,k in enumerate(x):
                            selected.append(dict(tag=tag,id=d['labels'][i],out=d['O'][i],new=d['u'][i],
                                mix=k,far_lo=int(k>1-1e-7),far_hi=int(k>1e-7)))
                        r,x=solve(d,q,b,True,limit=90)
                        for i,k in enumerate(x):
                            selected[len(selected)-len(x)+i]['far_integer']=int(k>.5)
                        results.append(dict(tag=tag,history=seed,**r))
                        print('integer',r['solver'],r['lo_gain'],r['proved_bound'],flush=True)
                        assert r['lo_gain']<=z['bound']+.001 and (r['lo_gain']>=z['lo_gain'] or r['solver']!=0)
                        a=np.floor(z['positions']*.6)
                        for fix,integer in [(0,False),(3144,False)]+([(3144,True)] if not quick else []):
                            z0=gap(d,z['cap'],a,fix,integer,60)
                            print('message relaxation',tag,z0,flush=True)
                            network.append(dict(tag=tag,q=q,near_limit=int(a),**z0))
                        assert abs((z['positions']-a-z['bound'])*BYTE-network[-(2 if quick else 3)]['lower_B'])<5
            if seed=='seed' and tag in ('trim','validTrim') and not quick:
                for ch in chains[tag]:
                    z,x=solve(d,skip=ch.group)
                    drops.append(dict(tag=tag,heldout=ch.name,chain=ch.group,**z))
        print('checked',tag,flush=True)
    write(results,out,'cut_lp');write(network,out,'cut_cover')
    write(selected,out,'cut_selection')
    if drops:write(drops,out,'cut_drop')
if __name__=='__main__':main()