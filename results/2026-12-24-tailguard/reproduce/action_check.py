"""Cross-arm timing pairs, client chains and finite-budget counterchecks. Reduced data only."""
import numpy as np
import pandas as pd
import sys
from pathlib import Path
from audit import write

def main(out):
    jobs=pd.read_csv(out/'action_jobs.csv')
    x=jobs.query('ncall==1')
    assert len(x)==813
    compare=[];tails=[];rec=[]
    for s,yy in x.groupby('series'):
        u=yy[yy.arm=='A'].set_index('id')
        v=yy[yy.arm=='B'].set_index('id')
        mask=u.index.intersection(v.index)
        columns=['d','p','name_end_s','param_end_s','call_end_s','stop_s','end_s']
        delta=v.loc[mask,columns]-u.loc[mask,columns]
        delta[['d','p']]/=1e9
        for k in columns:
            y=delta[k]
            compare.append(dict(series=s,name=k,n=len(y),mean=y.mean(),median=y.median(),
               later=(y>0).sum(),earlier=(y<0).sum(),inverts=((y>0)!=(delta.d>0)).sum()))
        for arm,g in yy.groupby('arm'):
            f=g.query('more_ok==1')
            for tag,j in [('name','name_end'),('parameters','param_end'),('function','function_end'),('xml','call_end')]:
                t=f[j+'_overlap_ms']*.001
                chk=np.minimum(f.end_s-f[j+'_s'],f.next_gap)
                assert abs(t-chk).max()<1e-6
                whole=f.end_s.sum()+f.next_gap.sum()
                tails.append(dict(series=s,arm=arm,signal=tag,n=len(f),overlap_s=t.sum(),gap_s=f.next_gap.sum(),
                    model_s=f.end_s.sum(),chain_s=whole,share=t.sum()/whole,ofgap=t.sum()/f.next_gap.sum(),
                    max_one_session=t.groupby(f.session).sum().max(),n_full=(t>=f.next_gap-1e-8).sum()))
            # Perfect message prediction at P request time, eligibility and budget known offline.
            # Countercheck that the k-1 bounds match an independent 0/1 purchase DP at 6.2%.
            total=jobs[(jobs.series==s)&(jobs.arm==arm)].output.sum();budget=int(.062*total)
            for tag,keep in [('all',np.ones(len(g),bool)),('low',g.low)]:
                h=g[keep]
                for k in ['first_nonblank','name_end','param_end','call_end','output']:
                    m=h[k].to_numpy(dtype=int)-1
                    options=np.zeros(budget+1,dtype=np.int32)
                    for a in m:
                        assert a>0
                        if a>budget:continue
                        options[a:]=np.maximum(options[a:],1+options[:-a])
                    assert options[-1]==(np.cumsum(np.sort(m))<=budget).sum()
                    rec.append(dict(series=s,arm=arm,group=tag,target=k,n=len(h),budget=budget,
                           exact=options[-1],hold65=h[k].sum()-len(h)))
    write(compare,out,'action_compare')
    write(tails,out,'action_chains')
    z=pd.DataFrame(rec)
    a=pd.read_csv(out/'action_budget.csv').query("fraction==.062")
    w=z.merge(a,on=['series','arm','group','target','n','budget'],validate='1:1')
    assert w.exact.eq(w.upper_bound).all() and len(w)==len(z)
    print(pd.DataFrame(compare).round(5).to_string(index=False))
    print(pd.DataFrame(tails).round(5).to_string(index=False))
if __name__=='__main__':main(Path(sys.argv[1]))
