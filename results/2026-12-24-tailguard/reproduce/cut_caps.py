"""Independent objectives in the one-switch menu. Offline information only.
python -B cut_caps.py OUT [--quick]. CPU only.
"""
from cut_witness import *
from scipy.sparse import csr_matrix,vstack

def solve(v,obj='lane_B',last=None,limit=90,near=.6,far=.45,q=.1):
    ref=v.groupby('chain').first()
    O=int(ref.O.sum());U=int(ref.U.sum())
    n=len(ref)
    eq=csr_matrix((np.ones(len(v)),(v.chain.values,np.arange(len(v)))),shape=(n,len(v)))
    cols=['near','far','far_out']
    cap=np.floor(np.array([U*near,U*far,O*q])+1e-8)
    if last is not None:
        cols+=['k'];cap=np.r_[cap,last]
    mat=vstack([eq,csr_matrix(v[cols].to_numpy(dtype=float).T)],format='csc')
    b=np.r_[np.ones(n),cap]
    C=LinearConstraint(mat,np.r_[np.ones(n),np.full(len(cols),-np.inf)],b)
    unit=BYTE if obj.endswith('_B') else 1
    goal=v[obj].to_numpy(dtype=float)/unit
    res=milp(goal,integrality=1,bounds=Bounds(0,1),constraints=C,options={'time_limit':limit,'mip_rel_gap':0})
    ans=dict(goal=obj,cap_A=int(cap[0]),cap_B=int(cap[1]),cap_out=int(cap[2]),count_cap=last,
         status=res.status,goal_primal=res.fun*unit if res.x is not None else None,
         goal_bound=res.mip_dual_bound*unit if res.mip_dual_bound is not None else None)
    if res.x is None:return ans,None
    g=v[res.x>.5]
    assert len(g)==g.chain.nunique()==n and (g[cols].sum().values<=cap).all()
    return ans,g

def sumcheck(chains,g,record=False):
    r,d=verify(chains,g,record)
    z={k:int(v0) for k,v0 in r.sum().items()}
    z.update(peak_B=int(r.peak_B.max()),peak_1s=float(r.peak_B.max()/125e6),burst_1s_2=int((r.peak_B>250e6).sum()),
           p50_1s=float(r.peak_B[r.peak_B>0].median()/125e6) if z['k'] else 0,
           near_frac=z['near']/z['U'],far_frac=z['far']/z['U'],out_frac=z['far_out']/z['O'])
    return z,d

def contrast(chains,g):
    pairs=[];stats=[]
    for mod in ['as_selected','x_to_a','all_a','x_to_b','all_x','first_x']:
        rs=[];dt=[]
        for r in g.itertuples():
            c=chains[r.chain]
            seq=labels(c,r.cut)
            if mod=='x_to_a':seq=seq.replace('X','A')
            elif mod=='x_to_b':seq=seq.replace('X','B')
            elif mod=='all_a':seq='A'*c.n
            elif mod=='all_x':seq='X'*c.n
            elif mod=='first_x':seq='X'+'A'*(c.n-1)
            z,x=replay(c,seq,True)
            rs.append(z);dt.extend(x)
        a=pd.DataFrame(rs)
        row=a.sum().to_dict()
        row['peak_B']=a.peak_B.max();row['all_area']=row['near_area']+row['far_area']
        row['read_B']=row['local_read_B']+row['far_read_B']
        row['mod']=mod;row['tag']=g.tag.iat[0]
        stats.append(row)
        if mod in ['as_selected','x_to_a']:
            pair=pd.DataFrame(dt)
            for col in ['near','far','lane_B']:assert pair[col].sum()==row[col]
            if mod=='as_selected':first=pair
            else:
                assert np.array_equal(pair.id,first.id)
                v=first['tag s chain id i act A B hit lane_B near far'.split()].copy()
                v['avoid_near']=pair.near-first.near;v['add_far']=first.far-pair.far
                v['by_own']=np.where(first.act=='X',first.A,0)
                assert (v.avoid_near.sum()==row['near']-stats[0]['near'])
                assert (v.add_far.sum()==stats[0]['far']-row['far'])
                pairs.append(v)
    return stats,pairs
def main():
    folder=Path(sys.argv[1])
    quick='--quick' in sys.argv
    clusters=loadchains(folder)
    r=[];w=[];stats=[];todo=[]
    old=pd.read_csv(folder/'cut_choices.csv')
    for tag in (['trim'] if quick else ['trim','validTrim']):
        chains=clusters[tag]
        v=pd.DataFrame([z for ch in chains for z in options(ch)])
        base=old[(old.tag==tag)&(old.q==.1)&(old.target==.4)]
        a,b=contrast(chains,base);stats+=a;todo+=b
        def test(name,pay='lane_B',last=None,peak=None,limit=70,first=False):
            u=v[v.cut<=1] if first else v
            if peak is not None:u=u[u.lane_B<=peak]
            ans,g=solve(u,pay,last,limit)
            meta=dict(tag=tag,method=name,peak_cap=peak,**ans)
            if g is not None:
                z,d=sumcheck(chains,g)
                meta.update(z)
                w.append(g.assign(method=name))
            r.append(meta)
            print(tag,name,ans['status'],(int(g.k.sum()),int(g.lane_B.sum()),int(g.lane_B.max())) if g is not None else '-',flush=True)
            return g
        test('first_turn_only',first=True)
        x=test('count','k')
        assert x is not None and r[-1]['status']==0
        test('one_less',last=x.k.sum()-1)
        assert r[-1]['status']==2
        for k in range(x.k.sum(),base.k.sum()):
            if k==x.k.sum() or not quick:test('max_%d'%k,last=k)
        # Binary search distinct levels. "Infeasible" must be solver status 2.
        levels=np.sort(v.lane_B.unique())
        hi=np.searchsorted(levels,base.lane_B.max());lo=0
        while hi>lo+1:
            i=(hi+lo)//2
            ans,g=solve(v[v.lane_B<=levels[i]],obj='k',limit=30)
            if g is not None:hi=i
            elif ans['status']==2:lo=i
            else:raise RuntimeError(ans)
        test('smaller_peak',peak=int(levels[lo]))
        assert r[-1]['status']==2
        test('best_peak',peak=int(levels[hi]))
        assert r[-1]['peak_B']==levels[hi]
        test('min_page','page_B')
        test('min_valid','raw_B')
        meta,_=sumcheck(chains,base)
        r.append(dict(tag=tag,method='min_bytes',status=0,goal='lane_B',**meta))
        w.append(base[v.columns].assign(method='min_bytes'))
    write(pd.DataFrame(r),folder,'switch_goals')
    write(pd.concat(w),folder,'switch_choices')
    write(pd.DataFrame(stats),folder,'switch_contrast')
    write(pd.concat(todo),folder,'switch_saved')
if __name__=='__main__':main()