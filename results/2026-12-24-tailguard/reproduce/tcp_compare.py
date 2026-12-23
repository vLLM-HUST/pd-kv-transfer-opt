"""Paired sensitivity, compact episode and throughput recomputation. Derived from public_tcp.py.
Input is the reduced tables alone. Durations and input vectors are verified on all 21 timed runs.
"""
from pathlib import Path
import sys
import pandas as pd
import numpy as np
from audit import write

def comparisons(a,base,test):
    u=a[a.config==base];v=a[a.config==test]
    def groups(x):
        mat={k:y.set_index('pos') for k,y in x.groupby('run',sort=True)}
        med=x.groupby('pos')[['a','input','out','ttft','end','tpot','h']].median()
        mat['median']=med
        return mat
    left=groups(u);right=groups(v)
    result=[]
    for l,x in left.items():
        for r,y in right.items():
            if (l=='median')!=(r=='median'):continue
            assert x.index.equals(y.index)
            assert np.array_equal(x[['input','out']].values,y[['input','out']].values)
            assert x.a.is_monotonic_increasing and y.a.is_monotonic_increasing
            hit=x.h>30
            z=dict(base=base,test=test,l=l,r=r,n=len(x),
                   offset_abs_max=(x.a-y.a).abs().max(),med_offset=(x.a-y.a).abs().median(),
                   less_gap_later=((x.h>y.h)&(x.end<y.end)).sum(),delayed_gap_victims=(hit&(y.end>x.end)).sum(),
                   no_worse=((x.end>=y.end)&(x.ttft>=y.ttft)&(x.h>=y.h)).sum())
            for k in ['ttft','tpot','end','h']:
                d=y[k]-x[k]
                z.update({k+'_better':(d<0).sum(),k+'_worse':(d>0).sum(),k+'_delta':d.mean()})
            result.append(z)
    return result

def summary(j):
    q=[]
    for k,g in j.groupby(['model','stage','config','rate','workload'],sort=True):
        v=dict(zip(['model','stage','config','rate','workload'],k));m=g.n.sum()
        v.update(repeats=len(g),n=m,out=g.out.sum(),seconds=g.duration.sum(),errors=g.errors.sum(),
                 tps=g.out.sum()/g.duration.sum(),low=g.tps.min(),high=g.tps.max())
        for col in 'ttft90 tpot90 h90 end90'.split():
            v[col]=g[col].median()
        for tag in ['avg30','avg50','max30','max50','play30_5','play30_20','play30_30','play50_30']:
            v[tag+'_worst']=(g[tag]/g.n).min()
            v[tag+'_best']=(g[tag]/g.n).max()
        q.append(v)
    return pd.DataFrame(q)

def episode(a,e):
    b=a[(a.config=='26_B3')|(a.config=='26_1P2D')]
    row=[];assign=[]
    ids=None
    for i,(k,g) in enumerate(b[b.config=='26_B3'].groupby('run')):
        pos=g[g.pos==127].iloc[0]
        assert pos.input==4107 and pos.out==49
        t=e[e.run==k]
        h=t[(t.rr_single==127)&(t.peers==1)].sort_values(['victim','t0'])
        assert len(h)==18 and h.groupby('victim').size().eq(2).all()
        jobs=tuple(h.victim.unique())
        if ids is not None:assert ids==jobs
        ids=jobs
        # Client SSE events can arrive on different connections in either order.
        # All midpoints inside the observed interval, some final timestamps trail by <=0.171 ms.
        mids=(h.t0+h.t1)/2
        assert (h.t0>=pos.a).all() and mids.between(pos.a,pos.a+pos.ttft).all()
        assert abs((h.t1.max()-pos.a)-pos.ttft)<.2
        for ix,r in enumerate(h.itertuples()):
            row.append(dict(repeat=i+1,new_pos=127,new_input=pos.input,new_start=pos.a,new_first=pos.a+pos.ttft,
                pos=r.victim,burst=(ix%2)+1,start=r.t0,end=r.t1,gap=r.gap))
    for k,g in b.groupby('run'):
        f=g[g.pos.isin(ids)]
        assert len(f)==9 and (f['out']>0).all()
        assign.append(dict(run=k,config=g.config.iloc[0],new_first=g.loc[g.pos==127,'ttft'].iloc[0],max_gap=f.h.max(),
            new_end=g.loc[g.pos==127,'end'].iloc[0],mean_maxgap=f.h.mean(),mean_ttft=f.ttft.mean(),
            mean_tpot=f.tpot.mean(),mean_end=f.end.mean(),cnt30=f.cnt30.sum()))
    return row,assign

def main(out):
    def D(s):return pd.read_csv(out/('tcp_'+s+'.csv'))
    a=D('azure_requests');e=D('events');v=D('quality');j=D('raw_runs')
    assert np.array_equal(v.run,j.run)
    v['model']=j.model
    pair=[]
    for base,test in [('26_B3','26_1P2D'),('26_B3','26_2P1D'),('26_B2','26_1P1D'),('31_B2','31_1P1D')]:
        pair.extend(comparisons(a,base,test))
    match=pd.DataFrame(pair)
    chk=D('pair_stats').query('group=="all"')
    for r in match[match.l=='median'].itertuples():
        t=chk[chk.test==r.test].iloc[0]
        for col in ['ttft','end','h','tpot']:
            assert t[col+'_improve']==getattr(r,col+'_better')
        assert r.less_gap_later==t.gap_only
    write(match,out,'tcp_crosspairs')
    events,cases=episode(a,e)
    write(cases,out,'tcp_case')
    write(events,out,'tcp_case_gaps')
    g=summary(v);write(g,out,'tcp_aggregates')
    print(match.query('test=="26_1P2D"')[['ttft_better','end_better','tpot_better','h_better','less_gap_later','offset_abs_max']].round(3))
    print(g.query('workload=="azure_conv"')[['config','n','out','seconds','tps','low','high','max30_worst','max50_worst']].round(3))
if __name__=='__main__':main(Path(sys.argv[1]))