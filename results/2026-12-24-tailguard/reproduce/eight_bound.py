"""Route-independent bound from the December 2 aggregate counters and verified ordered input.
No absolute clocks, no eviction assumptions. The first-use ceiling is attained for all
pages simultaneously by coloring ordered leaves of the prefix tree cyclically.
"""
import collections,sys
from pathlib import Path
import pandas as pd,numpy as np
from eight_history import source,PAGE,STATE,ATT

def pages_from_intersections(g,c):
 # Independent construction. A depth-d prefix can be shared iff common>=d*PAGE.
 # Count classes from the first true element of each row (earliest matching path).
 w=g.W.to_numpy()//PAGE
 hist=collections.Counter()
 previous=np.zeros(len(w),dtype='int64')
 for d in range(1,w.max()+1):
  ids=np.flatnonzero(w>=d)
  M=c[np.ix_(ids,ids)]>=d*PAGE
  assert M.diagonal().all()
  z=M.argmax(axis=1)
  assert np.array_equal(M,z[:,None]==z[None,:])
  hist.update(collections.Counter(z).values())
  previous[ids]+=(z!=np.arange(len(ids)))
 assert np.array_equal(previous,g.L.to_numpy()//PAGE)
 return hist

def pages_from_trie(g):
 # Label one new identity per page not shared with any earlier query.
 traces=[];n=0
 for x in g.itertuples():
  match=x.L//PAGE
  old=traces[int(x.all_prior_turn)][:match] if match else ()
  assert len(old)==match
  k=int(x.W//PAGE-match)
  traces.append(old+tuple(range(n,n+k)));n+=k
 counts=collections.Counter(i for a in traces for i in a)
 freq=collections.Counter(counts.values())
 assert len(counts)==n
 return traces,freq

def different_sites(paths,route):
 place=collections.defaultdict(set)
 for ls,d in zip(paths,route):
  for a in ls:place[a].add(d)
 return sum(len(x)-1 for x in place.values())

def minimum_objects(resources,target):
 if target<=0:return 0
 a=np.cumsum(sorted(resources,reverse=True))
 assert target<=a[-1]
 return int(np.searchsorted(a,target))+1

def main(root,folder):
 m,c,e,ref,_=source(root,folder)
 cross=pd.read_csv(folder/'cross_first.csv')
 assert cross[cross.page_class>0].groupby('page_class').session.nunique().eq(1).all()
 assert e['cache_key_count_at_start']==0 and e['D_supply']['matched_D_external_KV']==len(m)
 A=2*ATT;L=len(m);P=PAGE
 assert P==2048 and A==41943040 and STATE==64389120
 sectors=[1,2,3,4,6,8,12,16]
 records=[];routes=[];frequency=collections.Counter()
 for s,g in m.groupby('session'):
  g=g.sort_values('turn')
  paths,f=pages_from_trie(g)
  assert f==pages_from_intersections(g,c[s])
  frequency.update(f)
  sort_order=sorted(range(len(paths)),key=lambda k:paths[k])
  for k in sectors:
   label={i:j%k for j,i in enumerate(sort_order)}
   maximum=sum(n*(min(times,k)-1) for times,n in f.items())
   strict=different_sites(paths,[label[i] for i in range(len(paths))])
   assert strict==maximum
   naive=different_sites(paths,[i%k for i in range(len(paths))])
   records.append(dict(session=s,sites=k,n=len(paths),full=sum(map(len,paths)),distinct=sum(f.values()),single=f[1],
      max_new=maximum,ordered_witness=strict,alternating=naive))
   if k==2:
    routes.extend(dict(session=s,turn=i,destination=label[i]) for i in range(len(paths)))
 w=pd.DataFrame(records)
 out=pd.DataFrame(routes)
 U=(m.W//P).sum();old=(m.L//P)
 N=sum(frequency.values());R=int((m.W%P).sum());npartial=int((m.W%P>0).sum())
 assert N==U-old.sum() and U==sum(x*y for x,y in frequency.items())
 # Determine missing page-equivalents by three independent aggregate identities.
 def get_pages(x):
  assert x%P==0
  return int(x//P)
 D=get_pages(e['D_local_APC_tokens']);B=get_pages(e['P_local_APC_tokens']);G=get_pages(e['P_external_cache_tokens'])
 assert U*P+R==e['D_local_APC_tokens']+e['D_supply']['D_external_tokens']
 Dmiss=U-D
 assert Dmiss*P+R==e['D_supply']['D_external_tokens']
 assert e['matched_P_to_D_descriptor_bytes']==L*STATE+(Dmiss+npartial)*A
 computed=e['P_newly_computed_tokens'];Pmiss=U-B-G
 assert Pmiss*P+R==computed
 assert e['Store_GET_by_reader_and_source_coverage']['D']['logical_payload_bytes']==0
 pg=e['Store_GET_by_reader_and_source_coverage']['P']
 assert pg['logical_payload_bytes']==A*G+pg['calls']//2*STATE
 assert pg['calls']%2==0
 print('timed',e['successful_output_tokens'],e['offer_to_drain_s'],e['output_tokens_per_s'])
 values=[]
 for k in sectors:
  prec=w[w.sites==k]
  max_new=int(prec.max_new.sum())
  for name,M in [('D_in',Dmiss),('P_miss',Pmiss+G),('P_compute',Pmiss)]:
   excess=M-N
   lo=max(0,excess-max_new)
   row=dict(sites=k,measure=name,full=U,n=L,partial_pages=npartial,residue_positions=R,
      distinct=N,once=frequency[1],repeatable=N-frequency[1],missing=M,over_unique=excess,
      most_additional_first_uses=max_new,witness=prec.ordered_witness.sum(),alternate=prec.alternating.sum(),
      repeated_at_least=lo,pct_excess=100*lo/excess,
      n_requests_at_least=minimum_objects(old,lo),n_sessions_at_least=minimum_objects(old.groupby(m.session).sum(),lo),
      repeated_positions=lo*P,conditional_only=int(k!=2))
   if name=='D_in':
    row.update(transfer_B=lo*A,fraction_all=lo*A/e['matched_P_to_D_descriptor_bytes'])
   if name=='P_compute':
    row.update(fraction_all=lo*P/computed)
   values.append(row)
 a=pd.DataFrame(values)
 print(a[a.sites==2].T.to_string())
 hist=pd.DataFrame([dict(times=t,pages=n) for t,n in sorted(frequency.items())])
 for key,q in [('frequency',hist),('witness',out),('colors',w),('floor',a)]:q.to_csv(folder/f'eight_{key}.csv',index=False)
if __name__=='__main__':main(*map(Path,sys.argv[1:]))
