"""Exact prefix-union accounting and an offline two-objective feasibility test.
python -B frontier.py OUT [--quick]
This is a resource experiment, not an estimate of throughput or algorithm performance.
"""
from pathlib import Path
import sys,math,itertools,warnings
from collections import defaultdict
import numpy as np
from scipy.optimize import milp,Bounds,LinearConstraint
from scipy.sparse import coo_matrix
from placement import load,run_session,Conf,F,BYTE,write

def build(groups):
    """Split each new input at every later fork. Each segment has one first owner.
    Recovering any position is assumed here. The endpoint-only check uses a separate replay.
    """
    seq=[];edges={};off=0
    for s,turns in groups.items():
        for i,t in enumerate(turns):
            lo=max(t.cuts);W=t.row.W;assert (W-lo)==t.row.ideal
            assert len(t.cuts)==i+1
            matches={off+j:turns[j].cuts[i+1] for j in range(i+1,len(turns))}
            for end in sorted({W}|{l for l in matches.values() if l>lo}):
                assert end<=W
                if end>lo:
                    use=(off+i,)+tuple(j for j,val in matches.items() if val>=end)
                    edges[use]=edges.get(use,0)+end-lo
                    lo=end
            seq.append(t)
        off+=len(turns)
    return seq,edges

def replay(seq,y):
    work=delta=0;prior=[0];miss=[]
    for i,(t,d) in enumerate(zip(seq,y)):
        if t.k==1:prior=[0]
        if d:
            miss.append(0);continue
        avail=max(t.cuts[j] for j in prior)
        work+=t.row.W-avail
        miss.append(max(t.cuts)-avail)
        delta+=miss[-1];prior.append(t.k)
    return work,delta,miss

def verify(seq,edges,y):
    p,extra,miss=replay(seq,y)
    gain=sum(span for cand,span in edges.items() if all(y[j] for j in cand))
    d=sum(t.row.ideal for t,r in zip(seq,y) if r)
    assert gain==sum(edges.values())-p==d-extra and 0<=gain<=d
    return gain,extra,miss

def forced(groups,y,restore='exact'):
    j=0;records=[]
    for r in groups.values():
        z=['D' if flag else 'PD' for flag in y[j:j+len(r)]]
        records.extend(run_session(r,Conf(restore=restore,transfer='slice'),force=z));j+=len(r)
    return {key:sum(i[key] for i in records) for key in ['p','d','p_lag','fwd','p_area','d_area','p_input_load','d_input_load']}

def sparse(rows,n):
    i=[];j=[];a=[];lo=[];hi=[]
    for num,(row,l,u) in enumerate(rows):
        for p,v in row:
            if v:
                i.append(num);j.append(p);a.append(v)
        lo.append(l);hi.append(u)
    m=coo_matrix((np.array(a,dtype=float),(i,j)),shape=(len(rows),n)).tocsc()
    return LinearConstraint(m,lo,hi)

def constraints(edges,n,no_repeat):
    """y[i] = local input; z[e] = no P on edge. Laminar closures use O(n+|E|) rows."""
    incidence=[[] for _ in range(n)];pids=list(edges)
    for a,paths in enumerate(pids):
        for j in paths:incidence[j].append(a)
    links=set()
    for i,p in enumerate(incidence):
        k=i;last={i}
        for a in sorted(p,key=lambda l:len(pids[l])):
            assert last.issubset(pids[a])
            v=n+a
            links.add((v,k))
            k=v;last=set(pids[a])
    if no_repeat:
        for a,paths in enumerate(pids):links.add((paths[0],n+a))
    return [([(i,1),(j,-1)],-np.inf,0) for i,j in sorted(links)]

def solve(seq,edges,budget,floor,no_repeat=False,nodes=4000):
    w=np.array([t.row.ideal for t in seq],dtype=np.int64)
    n=len(seq);g=w+(w>0)*F
    num=n+len(edges)
    obj=np.zeros(num)
    if no_repeat:obj[:n]=-g
    else:obj[n:]=-np.array(list(edges.values()))
    lo=np.zeros(num);hi=np.ones(num)
    # A turn with no new work is free at D. Never make P recompute it.
    lo[:n][w==0]=1
    order=np.sort(w[w>0]);cs=np.r_[0,np.cumsum(order)]
    kmax=int(np.searchsorted(cs,budget,side='right')-1)
    kmin=max(0,math.ceil((floor-budget)/F))
    assert kmin<=kmax
    if kmin:
        hi[:n][w>budget-cs[kmin-1]]=0
        if kmin<len(order):
            lo[:n][(w>0)&(w<cs[kmin+1]-budget)]=1
    else:hi[:n][w>budget]=0
    assert np.all(lo[:n]<=hi[:n])
    for i,key in enumerate(edges):
        members=np.array(key);j=len(members)-(w[members]==0).sum()
        # The cheapest kmin-j items in the entire list are a valid optimistic floor on the others.
        if np.any(hi[members]==0) or w[members].sum()+cs[max(0,kmin-j)]>budget:
            hi[n+i]=0
    rows=constraints(edges,n,no_repeat)
    rows.append((list(enumerate(w)),0,budget))
    rows.append((list(enumerate((w>0).astype(int))),kmin,kmax))
    if floor:rows.append((list(enumerate(g)),floor,np.inf))
    rows.append(([(n+i,v) for i,v in enumerate(edges.values())],0,budget))
    bounds=Bounds(lo,hi);lc=sparse(rows,num)
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore',message='Unrecognized options')
        opt=dict(threads=1,random_seed=27,presolve=True)
        relax=milp(obj,bounds=bounds,constraints=lc,options=opt)
        assert relax.success
        lp=-relax.fun
        result=milp(obj,bounds=bounds,constraints=lc,integrality=np.r_[np.ones(n),np.zeros(len(edges))],
                options={**opt,'mip_rel_gap':.0005,'node_limit':nodes})
    if result.x is None:raise RuntimeError(str(result))
    y=(result.x[:n]>.5)
    assert np.abs(result.x[:n]-y).max()<1e-4
    assert int(w@y)<=budget and int(g@y)>=floor
    gain,extra,miss=verify(seq,edges,y)
    if no_repeat:assert extra==0
    val=int(g@y) if no_repeat else gain
    assert abs(val+result.fun)<.5 and val<=lp+1e-3
    upper=math.floor(min(lp,-result.mip_dual_bound)+1e-4)
    assert val<=upper
    cert=dict(feasible=val,bound=upper,lp_bound=round(lp,6),nodes=result.mip_node_count,
              gap=(upper-val)/max(1,val),num_free=int(np.sum(lo[:n]<hi[:n])))
    return y,cert

def cases(groups,group,limits,fracs,nodes):
    seq,edges=build(groups)
    w=np.array([t.row.ideal for t in seq],dtype=np.int64)
    g=w+(w>0)*F
    n=len(w)
    assert w.sum()==sum(edges.values())
    rng=np.random.default_rng(71107)
    for i in range(64):verify(seq,edges,rng.random(n)<rng.random())
    for k in limits:
        fixed=w<=k
        budget=int(w@fixed);total=int(g@fixed)
        assert np.all(w[~fixed]>max(w[fixed]))
        def record(y,ret,goal,cert):
            gain,extra,miss=verify(seq,edges,y)
            E=forced(groups,y)
            F0=forced(groups,y,'nativeD')
            assert sum(w[y])+sum(miss)==sum(w[y])+extra
            return (dict(group=group,n=n,edges=len(edges),k=k,goal=goal,retention_pct=ret,
             D_budget=budget,saved_ref_B=total*BYTE,base_work=int(w.sum()),base_B=int(g.sum())*BYTE,
             local=int(y.sum()),positive_local=int(((w>0)&y).sum()),
             D_used=int(w@y),true_P_saved=gain,repeat=extra,max_repeat=max(miss),
             lag_n=int((np.asarray(miss)>0).sum()),saved_B=int(g@y)*BYTE,remain_B=int(g@(~y))*BYTE,
             saved_fraction=(g@y)/total,p_relief=gain/w.sum(),repeat_frac=extra/max(int(w@y),1),
             exact_p=E['p'],exact_d=E['d'],exact_lag=E['p_lag'],exact_fwd=E['fwd'],exact_area=E['d_area'],
             exact_p_read=E['p_input_load'],exact_d_read=E['d_input_load'],nativeD_p=F0['p'],nativeD_d=F0['d'],
             nativeD_fwd=F0['fwd'],**cert),
             [dict(group=group,k=k,goal=goal,retention_pct=ret,id=t.row.id,d_cost=t.row.ideal,
                   D=int(q),catch_up=m) for t,q,m in zip(seq,y,miss)])
        gain=verify(seq,edges,fixed)[0]
        yield record(fixed,100,'short',dict(feasible=gain,bound=gain,lp_bound=None,nodes=0,gap=0,num_free=0))
        for frac in fracs:
            floor=int(math.ceil(total*frac/100))
            y,cert=solve(seq,edges,budget,floor,nodes=nodes)
            if cert['feasible']<gain:
                y=fixed
                cert['feasible']=gain;cert['gap']=(cert['bound']-gain)/max(1,gain)
            yield record(y,frac,'max_P',cert)
        y,cert=solve(seq,edges,budget,0,True,nodes)
        yield record(y,0,'zero_repeat_max_B',cert)

def test(groups):
    # Independent enumeration of small real trees, including a rejoining branch.
    for codes in [('swe-00',),('swe-07',),('swe-07','swe-21')]:
        tiny={s:groups[s][:12//len(codes)] for s in codes}
        seq,edges=build(tiny)
        w=np.array([t.row.ideal for t in seq])
        f=w+(w>0)*F
        b=int(w[w<=512].sum());t=math.ceil(f[w<=512].sum()*.75)
        max_p=max_b=0
        for bits in itertools.product((False,True),repeat=len(w)):
            if w@bits>b:continue
            gain,extra,_=verify(seq,edges,bits)
            if f@bits>=t:max_p=max(max_p,gain)
            if not extra:max_b=max(max_b,f@bits)
        for no_repeat,obj in [(True,max_b),(False,max_p)]:
            _,proof=solve(seq,edges,b,0 if no_repeat else t,no_repeat)
            assert proof['feasible']<=obj<=proof['bound'] and proof['feasible']==obj

def main():
    out=Path(sys.argv[1]);quick='--quick' in sys.argv
    groups=load(out)
    test(groups)
    summary=[];routes=[]
    for sel in ['plan','no_end17','seen']:
        sets={s:[t for t in g if sel=='plan' or (not t.row.end17 if sel=='no_end17' else t.row.seen)] for s,g in groups.items()}
        assert all(sets[s]==groups[s][:len(sets[s])] for s in groups)
        for row,detail in cases(sets,sel,[512,2048],[99,95,90,75,0] if not quick else [95],4000 if not quick else 50):
            summary.append(row);routes.extend(detail)
            print(sel,row['k'],row['goal'],row['retention_pct'],row['true_P_saved'],round(row['saved_fraction'],4),
                  row['feasible'],row['bound'],row['nodes'],flush=True)
        if quick:break
    tag='dry_' if quick else ''
    write(summary,out,tag+'frontier')
    write(routes,out,tag+'frontier_choices')
if __name__=='__main__':main()