"""Aggregate the PDD routing counterfactual and offline labels.
Usage python -B relay_stats.py REDUCED OUT
No individual service identifiers or prefix keys are written.
"""
import sys,math
from pathlib import Path
from collections import Counter
import numpy as np
import pyarrow.parquet as pq
import pandas as pd
from audit import write

def get(root):
    cols='week j W new primary seg n session best adjW adj out change cause kind complete last gap harness'.split()
    t=pq.read_table(root/'chain.parquet',columns=cols,use_threads=False).to_pandas()
    t=t[t.primary & (t.n>1)].reset_index(drop=True)
    w=np.fromfile(root/'after.bin',dtype='<i4').reshape(-1,9)
    assert np.array_equal(t[['week','j','W','new']].values,w[:,:4])
    t[["next1","next8","later","duration","next_gap"]]=w[:,4:]
    assert t.next_gap.eq(-1).equals(t["last"])
    assert (t.next_gap.shift().loc[t.j>0]==t.gap.loc[t.j>0]).all()
    assert len(t)==1179247
    assert (t[t['last']].later==0).all()
    assert (t.next1.shift().loc[t.j>0]==t.adj.loc[t.j>0]).all()
    t['mono']=t.adj==t.adjW
    t['fresh_end']=np.minimum(t.new,t.W-t.later)
    t['no_last']=t.fresh_end*(~t['last'])
    t['plus8']=t.fresh_end*(t.n-t.j>8)
    t['ancient']=np.maximum(0,t.later-np.maximum(t.best,t.next1))
    t=t[t.j>0].copy()
    t['low']=(t.new*2>t.W)
    t['run']=t.low.groupby([t.seg,(~t.low).cumsum()],sort=False).cumsum()
    t['cost']=t.out-1
    return t

def aggregate(g):
    keys=['by','period','cap','H','block','group']
    z=g.groupby(keys,as_index=False).agg({f:('max' if f in ['maxrun','max_repay','max_extra_tokens','extra_turns'] else 'sum') for f in g if f not in keys and f!='week'})
    z['gen']=z.src_tokens/z.output
    z['fraction']=z.attempt/z.n
    z['recoverable']=z.gross-z.never
    z['unseen']=z.never-z.terminal
    z['no_fixed']=(z.gross-z.recoup)/z.new
    z['fixed']=(z.gross-z.recoup+3144*z.skip)/(z.new+z.n*3144)
    z['residue']=z.gross-z.recoup-z.never
    assert (z.residue>=0).all()
    return z

def tally(tag,field,a,base):
    n=len(a)
    return dict(field=field,tag=str(tag),n=n,sessions=a.session.nunique(),chains=a.seg.nunique(),
                output=a.out.sum(),cost=a.cost.sum(),new=a.new.sum(),never=a.fresh_end.sum(),
                terminal=a.fresh_end[a['last']].sum(),nonterminal=a.no_last.sum(),after8=a.plus8.sum(),
                frac_all=a.new.sum()/base.new.sum(),no_last_share=a.no_last.sum()/base.new.sum(),
                frac_unreused=a.fresh_end.sum()/max(1,a.new.sum()),base_n=len(base),
                token_share=a.cost.sum()/base.out.sum(),base_new=base.new.sum(),base_out=base.out.sum(),
                later_than_next=a.ancient.sum())

def main():
    root,out=map(Path,sys.argv[1:3])
    g=pd.read_csv(out/'relay_free.csv');r=aggregate(g)
    write(r,out,'relay_summary')
    a=r.query("group==0 and block==16 and cap==-1 and H==50 and period==0").set_index('by')
    assert a.at['md','attempt']==441884 and a.at['p','attempt']==15299
    t=get(root);q=t[t.low].copy()
    assert len(q)==15299 and q.fresh_end.sum()==a.at['p','never']
    assert q.no_last.sum()==a.at['p','unseen'] and len(t)==a.at['p','n']
    assert q.new.sum()==a.at['p','gross'] and t.new.sum()==a.at['p','new']
    q['width']=pd.cut(q.W,[0,8192,32768,65536,131072,262144,524288,1048576,99999999])
    q['remain']=pd.cut(q.n-q.j-1,[-1,0,1,7,15,31,63,127,256,512,8192])
    detail=[]
    for col in ['width','remain','change','cause','kind','week','complete','harness']:
        for tag,u in q.groupby(col,observed=True):
            base=t[t[col]==tag] if col in ['week','complete','harness'] else t
            detail.append(tally(tag,col,u,base))
    write(detail,out,'relay_reuse')
    rank=q.groupby('session').no_last.sum().sort_values(ascending=False)
    write([dict(k=k,sessions=(rank>0).sum(),amount=rank.iloc[:k].sum(),fraction=rank.iloc[:k].sum()/rank.sum())
           for k in [1,5,10,20,50,100,200,500]],out,'relay_concentration')
    full=t.groupby('seg').W.transform('max')
    groups=[('all',t),('first12',t[t.week<=12]),('last4',t[t.week>12]),
            ('complete',t[t.complete]),('short128k',t[full<=131072]),
            ('short256k',t[full<=262144]),('no_eval',t[t.harness!='eval:swe-bench']),
            ('no_top20',t[~t.session.isin(rank.iloc[:20].index)]),
            ('no_top100',t[~t.session.isin(rank.iloc[:100].index)])]
    groups += [('week'+str(tag),u) for tag,u in t.groupby('week')]
    res=[]
    for lab,rows in groups:
        b=rows[rows.low].copy()
        for k in [1,2,3,4,8,16,32,64]:
            res.append(tally(k,lab,b[b.run>=k],rows))
    write(res,out,'relay_streak')
    print('series, rows',len(groups),len(t),len(q),q.no_last.sum(),q.plus8.sum())
if __name__=='__main__':main()
