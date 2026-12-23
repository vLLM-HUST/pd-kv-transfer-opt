"""Paired path audit. Descriptive comparisons, no random allocation of reuse/route."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd

def group(m):
 rows=[]
 for keys,g in m.groupby(['case','Ptype','Dtype']):
  t=dict(zip(['case','Ptype','Dtype'],keys))
  t.update(n=len(g),Dhit=(g.Dlocal>0).sum(),Phit=(g.Plocal>0).sum(),got=(g.Pget>0).sum(),
   forward_B=g.wire.sum(),reverse_B=g.Pget.sum(),computed=g.Pcalc.sum(),out=g.out.sum(),
   hbm_D=g.Dlocal.sum(),hbm_P=g.Plocal.sum(),later_D=(g.Dnext>0).sum(),later_Dhit=(g.Dreused>0).sum(),
   no_later_D_B=g.loc[g.Dnext==0,'wire'].sum())
  rows.append(t)
 return pd.DataFrame(rows)

def paired(m,folder):
 assert m.groupby(['s','t']).N.nunique().eq(1).all()
 m=m.copy()
 m['direction_total_B']=m.wire+m.Pget
 b=m[m.case=='b1-cap100'].merge(m[m.case=='b1-cap200'],on=['s','t','n','N'],suffixes=('_a','_b'),validate='1:1')
 assert len(b)==206
 def flip(r):
  return r.rename(columns={k:k[:-1]+('a' if k.endswith('_b') else 'b') for k in r.columns if k.endswith(('_a','_b'))})
 def by(side,status,other):
  x=b[side+'type_a'];y=b[side+'type_b']
  return pd.concat([b[(x==status)&y.isin(other)],flip(b[(y==status)&x.isin(other)])])
 out=[];changes=[]
 for side in ('D','P'):
  for name,first,second in [('new_seen','new',['adj','earlier']),('new_adj','new',['adj']),('new_earlier','new',['earlier']),('earlier_adj','earlier',['adj'])]:
   a=by(side,first,second)
   if name=='new_seen':changes.append(a.assign(side=side))
   for subgroup,g in [('all',a),('both_destinations_equal',a[(a.P_a==a.P_b)&(a.D_a==a.D_b)]),
                      ('a100',a[a.case_a=='b1-cap100']),('a200',a[a.case_a=='b1-cap200'])]:
    if not len(g):continue
    for key in 'wire Pget direction_total_B Dqueue Drestore Dsubmit Dafter Dother Dfirst Pcalc Pget_s Pwait Pservice Ptime TTFT out'.split():
     x=g[key+'_a'];y=g[key+'_b'];delta=x-y
     out.append(dict(side=side,pair=name,subset=subgroup,field=key,n=len(g),sessions=g.s.nunique(),
      smaller_b=(delta>0).sum(),equal=(delta==0).sum(),smaller_a=(delta<0).sum(),
      total_a=x.sum(),total_b=y.sum(),mean_a=x.mean(),mean_b=y.mean(),mean_delta=delta.mean(),
      median_delta=delta.median(),p10_delta=delta.quantile(.1),p90_delta=delta.quantile(.9)))
 pd.DataFrame(out).to_csv(folder/'r43_pairs.csv',index=False,float_format='%.9f')
 pd.concat(changes).to_csv(folder/'r43_opposite.csv',index=False,float_format='%.9f')
 for z in changes:
  if z.side.iloc[0]=='D':
   print('D paired lower B,restore/first/TTFT all earlier',((z.wire_a>z.wire_b)&(z.Drestore_a>z.Drestore_b)&(z.Dfirst_a>z.Dfirst_b)&(z.TTFT_a>z.TTFT_b)).sum())
 print('same output count across methods', (b.out_a==b.out_b).sum())

if __name__=='__main__':
 root=Path(sys.argv[1])
 v=pd.read_csv(root/'r43_paths.csv')
 m=v[(v.lane=='traced')&(v.t>0)]
 group(m).to_csv(root/'r43_groups.csv',index=False)
 paired(m,root)
