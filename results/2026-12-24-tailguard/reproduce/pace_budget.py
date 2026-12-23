"""Exact virtual service accounting from the P sender's own clock and independent D receipt windows.
No sender/receiver wall-clock subtraction. The duration after the per-chunk nominal service
and prior reservations captures *all* other elapsed time. It does not isolate a cause.
"""
import sys,math,collections
from pathlib import Path
import numpy as np,pandas as pd
from audit import rows,STATE,ATT
CHUNK=256*1024
def intervals(g,start,end):
 s=g[start].values;e=g[end].values
 points,n=np.unique(np.r_[s,e],return_inverse=True)
 i,j=n[:len(s)],n[len(s):]
 k=(np.bincount(i,minlength=len(points))-np.bincount(j,minlength=len(points))).cumsum()[:-1]
 assert (k>=0).all()
 dt=np.diff(points)
 one=lambda p:np.r_[0.,np.cumsum(dt*p)][j]-np.r_[0.,np.cumsum(dt*p)][i]
 assert (k<=4).all()
 return np.bincount(k,weights=dt,minlength=5),one(k==1),one(1/np.maximum(1,k))
def sender(root,folder):
 rr=pd.read_csv(folder/'inflight_ranks.csv')
 status=[]
 for series,place in [('pilot',root),('diag',root/'diagnosis')]:
  for arm,gbps in [('A',5),('B',1)]:
   entries=[]
   for f in (place/arm).glob('**/events-*.jsonl.gz'):
    for row in rows(f):
     if row['event']=='sent':
      row.pop('request',None);entries.append(row)
   g=pd.DataFrame(entries).sort_values('send_start').reset_index(drop=True)
   z=rr[(rr.series==series)&(rr.arm==arm)]
   assert len(g)==len(z)+64
   assert g.iloc[:64].ts_ns.max()<g.iloc[64:].send_start.min()
   a=int(g.send_start.min())
   b=g.attention+g.conv+g.recurrent
   assert (g.conv+g.recurrent==STATE//2).all() and (g.attention%ATT==0).all()
   assert collections.Counter(zip(g['rank'].iloc[64:],b.iloc[64:]))==collections.Counter(zip(z['rank'],z.wire_B))
   for idx,r in enumerate(g.itertuples()):
    n=b.iloc[idx];k,l=divmod(n,CHUNK)
    expected=k*((CHUNK*8+gbps-1)//gbps)+(8*l+gbps-1)//gbps
    residual=r.ts_ns-r.send_start-r.queued_ns-expected
    assert residual>=0
    status.append(dict(series=series,arm=arm,phase='warm' if idx<64 else 'test',rank=r.rank,
     seq=idx,bytes=n,pages=r.attention//ATT,chunks=k+int(l!=0),
     begin_ns=r.send_start-a,end_ns=r.ts_ns-a,ideal_ns=expected,queued_ns=r.queued_ns,
     elapsed_ns=r.ts_ns-r.send_start,rest_ns=residual,
     d2h_ns=r.d2h_end-r.d2h_start))
 return pd.DataFrame(status)
def analysis(data,folder):
 d=pd.read_csv(folder/'inflight_ranks.csv')
 s=[];alltx=[];collect=[]
 for keys,g in data.groupby(['series','arm','phase']):
  series,arm,phase=keys;gbps={'A':5,'B':1}[arm]
  g=g.copy()
  t,solo,k=intervals(g,'begin_ns','end_ns');active=t[1:].sum()/1e9
  g['solo']=solo/1e9;g['share_s']=k/1e9
  g['only']=g.solo*1e9>=g.elapsed_ns-10
  g['residual_us']=g.rest_ns/1000/g.chunks
  g['gbps']=g.bytes*8/g.elapsed_ns
  assert abs(g.share_s.sum()-active)<1e-5
  alltx.append(g);priced=g.ideal_ns.sum()/1e9
  assert active+1e-6>=priced
  rx=None
  if phase=='test':
   q=d[(d.series==series)&(d.arm==arm)]
   tr,_,_=intervals(q,'first_ns','received_ns')
   rx=tr[1:].sum()/1e9
  u=g[g['only']]
  f=dict(series=series,arm=arm,phase=phase,n=len(g),target=gbps,bytes=g.bytes.sum(),chunks=g.chunks.sum(),
    active_s=active,D_rx_s=rx,paid_s=priced,unpriced_s=active-priced,during_Gbps=g.bytes.sum()*8/1e9/active,paid_fraction=priced/active,
    rx_Gbps=(g.bytes.sum()*8/1e9/rx if rx else None),
    single_s=t[1]/1e9,two_s=t[2]/1e9,three_s=t[3]/1e9,four_s=t[4]/1e9,flow_s=g.elapsed_ns.sum()/1e9,
    previous_s=g.queued_ns.sum()/1e9,remaining_flow_s=g.rest_ns.sum()/1e9,paid_sum_us=g.ideal_ns.sum()/g.chunks.sum()/1000,
    rest_sum_us=g.rest_ns.sum()/g.chunks.sum()/1000,rest50_us=g.residual_us.median(),rest90_us=g.residual_us.quantile(.90),
    overlap_idle_min=max(0.,(t[2:].sum()/1e9-priced)),never_overlap=len(u),solo_p50=u.gbps.median(),solo_q_ns=u.queued_ns.sum())
  s.append(f)
  for r in range(2):
   for a,b in g[g['rank']==r].groupby('pages'):
    collect.append(dict(series=series,arm=arm,phase=phase,rank=r,pages=a,n=len(b),bytes=b.bytes.sum(),
      rest50_us=b.residual_us.median(),rest90_us=b.residual_us.quantile(.9),paid=b.ideal_ns.sum()/1e9,elapsed=b.elapsed_ns.sum()/1e9,
      previous=b.queued_ns.sum()/1e9,other=b.rest_ns.sum()/1e9,solo=b.solo.sum(),share=b.share_s.sum()))
 for n,v in [('flows',pd.concat(alltx)),('groups',pd.DataFrame(collect)),('summary',pd.DataFrame(s))]:
  v.to_csv(folder/f'pace_{n}.csv',index=False,float_format='%.9f')
 print(pd.DataFrame(s).round(4).T.to_string())
if __name__=='__main__':
 root,folder=map(Path,sys.argv[1:3])
 analysis(sender(root,folder),folder)