"""Check all pairs of TTFT and generation limits for the fixed 600 positions.
Also checks all pairs of TTFT and completion (e2e) limits.
Wholly observational. No interpolation and no extrapolation from this feed.
Derived from Sunghyun Jun, Chunk First v1.0, CC BY 4.0.
"""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from audit import write

def steps(rows,times,col):
    # A[x,k] = least bound on y permitting k+1 requests when TTFT <= x.
    a=rows[['ttft',col]].to_numpy()
    y=np.where(a[:,0][None,:]<=times[:,None],a[:,1][None,:],np.inf)
    y.sort(axis=1)
    assert np.array_equal(np.isfinite(y).sum(axis=1),np.searchsorted(np.sort(a[:,0]),times,side='right'))
    return y

def proof(a,b,field):
    # sufficient bounds, simultaneous preconditions at y's kth order and t's kth order.
    at=np.array([np.sort(z.ttft.values) for z in a]);av=np.array([np.sort(z[field].values) for z in a])
    bt=np.array([np.sort(z.ttft.values) for z in b]);bv=np.array([np.sort(z[field].values) for z in b])
    row=pd.DataFrame({'k':np.arange(1,av.shape[1]+1),
        'max_t_ref':at.max(),'min_t_test':bt.min(0),'max_k_ref':av.max(0),'min_k_test':bv.min(0),
        'min_k_ref':av.min(0),'max_k_test':bv.max(0),'max_t_test':bt.max()})
    row['sufficient']=(row.max_t_ref<=row.min_t_test)&(row.max_k_ref<=row.min_k_test)
    return row

def check(a,b,kinds):
    times=np.unique(np.concatenate([q.ttft.to_numpy() for q in a+b]))
    for field in kinds:
        # These matrices change only at the enumerated observed TTFT thresholds.
        # For each target k, A<=B for all rows iff every successful B service
        # contract for that k can also be met by A.
        ma=np.stack([steps(q,times,field) for q in a])
        mb=np.stack([steps(q,times,field) for q in b])
        def coverage(l,r):return np.all(l<=r,axis=0)
        z=proof(a,b,field)
        z['metric']=field
        z['n_t']=len(times)
        xl=ma.max(axis=0);xh=ma.min(axis=0)
        yl=mb.max(axis=0);yh=mb.min(axis=0)
        z['all_ref_covers_any_test']=coverage(xl,yh)
        z['all_test_covers_any_ref']=coverage(yl,xh)
        z['worst_ref_covers_worst_test']=coverage(xl,yl)
        z['worst_test_covers_worst_ref']=coverage(yl,xl)
        z['pairs_ref_covers_test']=sum(coverage(u,v).astype(int) for u in ma for v in mb)
        z['pairs_test_covers_ref']=sum(coverage(u,v).astype(int) for u in mb for v in ma)
        assert (z.all_ref_covers_any_test==(z.pairs_ref_covers_test==len(a)*len(b))).all()
        assert (z.all_test_covers_any_ref==(z.pairs_test_covers_ref==len(a)*len(b))).all()
        assert (z.all_ref_covers_any_test|~z.sufficient).all()
        # Witness: first x with all test runs feasible at some Y but no ref run feasible.
        for name,l,r in [('test',yl,xh),('ref',xl,yh)]:
            ix=np.argmax(l<r,axis=0);j=np.arange(len(z));sel=(l<r).any(0)
            z['exclusive_'+name]=sel
            z['witness_t_'+name]=np.where(sel,times[ix],np.nan)
            z['witness_y_'+name]=np.where(sel,l[ix,j],np.nan)
            # Independent count at witness for selected service levels.
            for pos in [0,299,539,569,593,597,598,599]:
                if pos<len(z) and sel[pos]:
                    t=times[ix[pos]];cap=l[ix[pos],pos]
                    def hit(xx):return [((q.ttft<=t)&(q[field]<=cap)).sum() for q in xx]
                    ok,fail=(a,b) if name=='ref' else (b,a)
                    assert min(hit(ok))>=pos+1 and max(hit(fail))<pos+1
        yield z

def ranges(s):
    ids=s.k.to_numpy()
    if not len(ids):return ''
    return ' '.join(str(p[0])+'..'+str(p[-1]) if len(p)>1 else str(p[0]) for p in np.split(ids,np.where(np.diff(ids)!=1)[0]+1))

def main(out):
    v=pd.read_csv(out/'tcp_azure_requests.csv')
    q=pd.read_csv(out/'tcp_quality.csv')
    assert v.aligned.all() and v.ok.all() and v.out.min()>=2
    def readings(name):
        x=[z for _,z in v[v.config==name].groupby('run')]
        assert len(x)==3 and all(len(z)==600 for z in x)
        return x
    records=[]
    for f,g in [('26_B3','26_1P2D'),('26_B3','26_2P1D'),('26_B2','26_1P1D'),('31_B2','31_1P1D')]:
        a=readings(f);b=readings(g)
        for r in check(a,b,['tpot','h','end']):
            r.insert(0,'ref',f);r.insert(1,'test',g)
            r['lowest_ref_tps']=q[(q.config==f)&(q.workload=='azure_conv')].tps.min()
            r['highest_test_tps']=q[(q.config==g)&(q.workload=='azure_conv')].tps.max()
            records.append(r)
    data=pd.concat(records,ignore_index=True)
    write(data,out,'tcp_cover')
    summary=[]
    for (x,y,c),t in data.groupby(['ref','test','metric']):
        row=dict(ref=x,test=y,metric=c)
        for col in ['sufficient','all_ref_covers_any_test','worst_ref_covers_worst_test','exclusive_test','exclusive_ref']:
            row[col]=ranges(t[t[col]])
        summary.append(row)
    write(summary,out,'tcp_cover_ranges')
    print(pd.DataFrame(summary).to_string(index=False))
if __name__=='__main__':main(Path(sys.argv[1]))
