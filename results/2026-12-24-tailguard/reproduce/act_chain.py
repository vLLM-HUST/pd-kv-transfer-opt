"""Offline upper/lower bounds for optional activation transfer when a prior shared state is required.

One item is one turn. D always reaches the input endpoint, whether by direct prefill or PD.
A third action may be selected only when the immediately prior input endpoint is the correct
restore point AND was also computed by P. An activation transfer commits a matching new endpoint.
We verify selected paths in the independent two-pool replay. No reverse writes, no evictions.
Hardware feasibility, numerical equivalence and deadlines are not implied.
"""
from pathlib import Path
import pandas as pd, numpy as np,sys,itertools
from scipy.optimize import milp, LinearConstraint, Bounds
from scipy.sparse import coo_matrix
from activation import config, BYTE
from placement import load,run_session,Conf
from audit import write

def solve(x,action,k,protect,check=False,slack=0.):
    n=len(x)
    yes=(x.d<=k).to_numpy()
    pay=x.full_cost.to_numpy(dtype=np.int64)
    W=x.W.to_numpy(dtype=np.int64)
    basic=x.wire0.to_numpy(dtype=np.int64)//BYTE
    assert np.all(basic*BYTE==x.wire0)
    # Select either the entire turn for D or just part of its processing. The default is PD.
    if action!='local':
        mask=x.ok & (x[action+'_B']<x.wire0)
        who=np.flatnonzero(mask.to_numpy())
        parts=x.loc[mask,action+'_cost'].to_numpy(dtype=np.int64)
        values=basic[who]-x.loc[mask,action+'_B'].to_numpy(dtype=np.int64)//BYTE
        assert np.all((basic[who]-values)*BYTE==x.loc[mask,action+'_B'])
    else:
        who=np.array([],dtype=np.int64)
        parts=values=who
    cost=np.r_[pay,parts]
    reward=np.r_[basic,values]
    ri=[];ci=[];co=[];rhs=[]
    def bound(ix,w,b):
        ri.extend([len(rhs)]*len(ix));ci.extend(ix);co.extend(w);rhs.append(b)
    for l,i in enumerate(who):
        bound([i,n+l],[1,1],1)
        if x.session.iloc[i]==x.session.iloc[i-1] and i>0:
            assert x.prev.iloc[i]==x.W.iloc[i-1]
            bound([i-1,n+l],[1,1],1)
    bound(range(len(cost)),cost/1.e12,pay[yes].sum()/1.e12)
    min_n=int(yes.sum())-int(slack*(~yes).sum())
    min_w=W[yes].sum()-int(slack*W[~yes].sum())
    if protect:
        bound(range(n),-np.ones(n),-min_n)
        bound(range(n),-W/1.e5,-min_w/1.e5)
    mat=coo_matrix((co,(ri,ci)),shape=(len(rhs),len(cost))).tocsc()
    A=LinearConstraint(mat,-np.inf,rhs)
    fallback=np.r_[yes,np.zeros(len(parts),dtype=bool)]
    sol=milp(-reward.astype(float),integrality=np.ones(len(cost)),bounds=Bounds(0.,1.),constraints=A,
             options={'mip_rel_gap':0.0005,'node_limit':800})
    assert sol.status in (0,1) or 'Solution limit reached' in sol.message,sol.message
    lp=milp(-reward.astype(float),bounds=Bounds(0.,1.),constraints=A)
    assert lp.success
    def valid(t):
        m=t[:n]
        return ((cost@t)<=pay[yes].sum() and
                (not protect or (m.sum()>=min_n and W[m].sum()>=min_w)) and
                (mat@t<=np.array(rhs)+1e-8).all())
    assert valid(fallback)
    t=sol.x>.5 if sol.x is not None else fallback
    if not valid(t) or reward@t<reward@fallback:t=fallback
    assert valid(t)
    lo=int(reward@t)
    hi=int(np.ceil(-lp.fun+1e-3))  # Always use independent continuous relaxation for the bound.
    if check:
        possible=[]
        for p in itertools.product([0,1],repeat=len(cost)):
            z=np.array(p,dtype=bool)
            if valid(z):possible.append(reward@z)
        assert lo<=max(possible)<=hi
    assert lo<=hi
    tags=np.where(t[:n],'D','PD').astype(object)
    tags[who[t[n:]]]=action
    return dict(saved=lo*BYTE,bound=hi*BYTE,before=int(basic.sum()*BYTE),
                full=int(t[:n].sum()),partial=int(t[n:].sum()),T_full=int(yes.sum()),solver=sol.status,
                D_cap=int(pay[yes].sum()),D_used=int(cost@t),prompt_W=int(W[~t[:n]].sum()),T_W=int(W[~yes].sum())),tags

def audit(x,r,tags,action,pools):
    acts=dict(zip(x.id,tags))
    rows=[]
    for s,z in x.groupby('session',sort=False):
        turns=pools[s][:len(z)]
        assert [q.row.id for q in turns]==z.id.to_list()
        force=['D' if acts[i]=='D' else 'PD' for i in z.id]
        a=run_session(turns,Conf(),force=force)
        rows.extend(a)
    h=pd.DataFrame(rows).set_index('id').loc[x.id].reset_index()
    assert (h.wd==x.d).all()
    m=~np.isin(tags,['D','PD'])
    assert (h.wp[m]==h.wd[m]).all() and (h.rp[m]==x.prev[m]).all()
    if action!='local':h.loc[m,'fwd']=x.loc[m,action+'_B']
    assert h.fwd.sum()==r['before']-r['saved']
    info=dict(p_calc=h.p.sum(),p_read=h.p_input_load.sum(),p_lag=h.p_lag.sum(),d_calc=h.d.sum())
    return info

def main():
    out=Path(sys.argv[1])
    x=pd.read_csv(out/'plan.csv')
    pools=load(out)
    for k,flag in [(512,True),(256,False),(1024,True)]:
        solve(config(x.iloc[:7]),'groups',k,flag,True)
    rows=[];choices=[]
    for name,part in [('plan',x),('seen',x[x.seen])]:
        for k in ([128,256,512,1024,2048] if name=='plan' else [256,512,2048]):
            for slack in ([-1.,0.,.01,.05,.1,.25,.5,1.] if k==512 else [-1.,0.]):
                protect=slack>=0
                for action in ['local','hidden','groups']:
                    if action=='hidden' and k>=1024:continue
                    tot=[];tags=[];xx=[]
                    for home,g in part.groupby('decode'):
                        q=config(g)
                        r,t=solve(q,action,k,protect,slack=max(0,slack))
                        xx.append(q);tags.extend(t);tot.append(r)
                    q=pd.concat(xx,ignore_index=True)
                    r=pd.DataFrame(tot).sum().to_dict()
                    info=audit(q,r,np.array(tags),action,pools)
                    if action=='local':base=r
                    if name=='plan' and k==512:
                        choices.extend(dict(id=i,protect=protect,slack=slack,mode=action,selected=t) for i,t in zip(q.id,tags))
                    rows.append(dict(group=name,budget=k,protect=protect,slack=slack,mode=action,**r,**info,
                         left=r['before']-r['saved'],gain_min=max(0,r['saved']-base['bound']),
                         gain_max=max(0,r['bound']-base['saved'])))
                    print(name,k,protect,action,r['full'],r['partial'],round(rows[-1]['gain_min']/1e9,3),round(rows[-1]['gain_max']/1e9,3),flush=True)
    write(rows,out,'act_chain');write(choices,out,'act_routes')
if __name__=='__main__':main()