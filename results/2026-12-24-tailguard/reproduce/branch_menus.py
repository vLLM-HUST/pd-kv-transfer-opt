"""Oracle alternatives for complete-site vs staged choices by rendered-prefix branch.
Uses only released histories in replay. Placement is OFFLINE. No latency prediction.
python -B branch_menus.py OUT
"""
from cut_witness import *
from cut_caps import solve
from itertools import combinations
from collections import defaultdict
def slice_chain(ch,idx,key):
    g=ch.g.iloc[idx].reset_index(drop=True)
    h=np.ix_(idx,idx)
    return Chain(ch.tag,key,g,ch.w[idx],ch.cut[h],ch.exact[h],ch.grid[h],ch.u[idx],ch.y[idx])

def split(chains):
    parts=[];log=[]
    for ch in chains:
        s=ch.g.side.to_numpy();sides=sorted(set(s[1:]))
        p,q=np.where(np.not_equal.outer(s,s))
        assert np.all(ch.cut[p,q]<=ch.cut[p,0])
        # Cannot acquire a new grid or endpoint for one branch by traversing another.
        assert np.all(np.maximum(ch.grid[p,q],ch.exact[p,q])<=np.maximum(ch.grid[p,0],ch.exact[p,0]))
        for branch in sides:
            k=len(parts);idx=np.r_[0,1+np.where(s[1:]==branch)[0]]
            sub=slice_chain(ch,idx,k)
            assert sub.union(range(1,sub.n+1))==sub.work
            turns=sub.w[1:-1]-np.diagonal(sub.cut[1:,1:],1)
            parts.append(sub)
            log.append(dict(tag=ch.tag,chain=k,original=ch.group,s=ch.name,branch=branch,n=sub.n,work=sub.work,out=sub.output,
                        rewrites=int((turns>0).sum()),removed=int(turns.sum()),max_erase=max(turns,default=0)))
    assert sum(x.work for x in parts)==sum(x.work for x in chains)
    assert sum(x.output for x in parts)==sum(x.output for x in chains)
    return parts,log

def menus(parts):
    for ch in parts:
        vals=list(options(ch))
        a=next(x for x in vals if x['cut']==0)
        u=np.maximum(ch.exact,ch.grid)
        costs=ch.w-np.tril(u,-1).max(1)
        costs[0]=0
        for opt in vals:
            r=opt['cut'];seq=labels(ch,r)
            yield dict(**opt,style='fixed' if r<=0 else 'out',seq=seq)
        # No message: A serves some initial requests and B all the rest.
        for r in range(1,ch.n):
            hist=np.r_[0,r+1:ch.n+1]
            other=int((ch.w[hist][1:]-np.tril(u[np.ix_(hist,hist)],-1).max(1)[1:]).sum())
            item={**a,'cut':r,'near':int(costs[1:r+1].sum()),'far':other,
                'far_out':int(ch.y[r+1:].sum()),'tasks_far':ch.n-r,'mode':'AB'}
            yield dict(**item,style='in',seq='A'*r+'B'*(ch.n-r))

def check(orig,parts,g):
    acts={}
    for x in g.itertuples():
        ch=parts[x.chain]
        rr,_=replay(ch,x.seq)
        for name in ['near','far','far_out','k','lane_B','tasks_far','O','U']:
            assert rr[name]==getattr(x,name)
        for i,a in enumerate(x.seq,1):
            j=ch.g.id.iat[i]
            assert j not in acts
            acts[j]=a
    t=[];detail=[]
    for ch in orig:
        seq=''.join(acts[r] for r in ch.g.id[1:])
        z,steps=replay(ch,seq,True)
        t.append(z);detail+=steps
    summary=pd.DataFrame(t)
    assert len(detail)==len(acts)
    for name in ['near','far','far_out','k','lane_B','page_B','raw_B','tasks_far','O','U']:
        assert summary[name].sum()==g[name].sum()
    z=summary.sum().to_dict()
    z['peak_B']=summary.peak_B.max()
    z['x_sessions']=(summary.k>0).sum()
    z['B_sites']=(summary.tasks_far>0).sum()
    z['near_frac']=z['near']/z['U'];z['far_frac']=z['far']/z['U'];z['out_frac']=z['far_out']/z['O']
    return z,detail

def study(orig,tag,out,quick=False):
    parts,lg=split(orig)
    v=pd.DataFrame(menus(parts))
    print(tag,'parts',len(parts),'choices',len(v),flush=True)
    plans=[];results=[];steps=[]
    def test(x,label,obj='lane_B',last=None,q=.10,near=.60,far=.45,limit=55):
        ans,g=solve(x,obj,last,limit,near=near,far=far,q=q)
        row=dict(tag=tag,method=label,near_limit=near,far_limit=far,q=q,**ans)
        if g is not None:
            z,t=check(orig,parts,g)
            row.update(z)
            plans.append(g.assign(method=label,q=q))
            steps.extend([dict(**i,method=label,q=q) for i in t])
        results.append(row)
        print(label,ans['status'], (z['k'],z['near'],z['far'],z['far_out'],z['lane_B'],z['peak_B']) if g is not None else '-',ans['goal_bound'],flush=True)
        return g
    fixed=v[v['style']=='fixed'];sweep=v[v['style']!='in']
    no=v[v.k==0]
    first=sweep[(sweep.cut<=1)]
    test(fixed,'fixed','near',near=1.1)
    test(no,'whole','near',near=1.1)
    test(no,'whole_unlimited','near',near=1.1,far=2)
    test(first,'first')
    g=test(sweep,'fixed_plus_switch')
    r=test(v,'whole_plus_switch')
    if not quick and tag in ('trim','validTrim','plan') and r is not None and r.k.sum():
        x=test(v,'count','k')
        if x is not None and results[-1]['status']==0:
            k=x.k.sum()
            test(v,'min_count',last=k)
            test(v,'less',last=k-1)
        hi=int(r.lane_B.max())
        if hi:
            levels=np.sort(v.lane_B.unique())
            a=0;b=np.searchsorted(levels,hi)
            while b>a+1:
                i=(a+b)//2
                res,solution=solve(v[v.lane_B<=levels[i]],'k',limit=25)
                if solution is not None:b=i
                elif res['status']==2:a=i
                else:break
            if b==a+1:
                test(v[v.lane_B<=levels[b]],'min_peak')
                test(v[v.lane_B<=levels[a]],'lower_peak')
    return results,plans,steps,lg
def main():
    out=Path(sys.argv[1])
    cases=loadchains(out)
    s=[];p=[];r=[];m=[]
    for tag in ['trim','plan','validTrim','pilotA','pilotB','validClean']:
        x,y,z,w=study(cases[tag],tag,out,'--quick' in sys.argv)
        s+=x;p+=y;r+=z;m+=w
    write(s,out,'branch_summary')
    write(pd.concat(p),out,'branch_choices')
    write(r,out,'branch_steps')
    write(m,out,'branch_cohorts')
if __name__=='__main__':main()