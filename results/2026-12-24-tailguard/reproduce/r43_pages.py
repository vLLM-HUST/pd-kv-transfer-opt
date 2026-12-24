"""Per-prefix accounting with independent per-session and per-endpoint sets.
Input is a published ledger of 1024-token page labels. Neither identifiers nor text are exported.
Run after r43_reuse.py. No simulated endpoint timing or counterfactual routing here.
"""
from pathlib import Path
import json,sys,hashlib,gzip,collections
import pandas as pd
import numpy as np
from r43_reuse import PAGE,PER_PAGE,TAIL

def read_index(root):
 p=root/'2026-11-21-terminal-handoff-cohort'
 raw=p/'prefix-ledger.json.gz'
 info=json.loads((p/'summary.json').read_text('utf-8'))
 assert hashlib.sha256(raw.read_bytes()).hexdigest()==info['prefix_ledger_sha256']
 index=json.loads(gzip.decompress(raw.read_bytes()))
 assert len(index)==254
 for name in ['2026-11-20-r43-native-decode-apc','2026-11-20-r43-native-decode-apc-methods']:
  w=json.loads((root/name/'manifest.json').read_text('utf-8'))['workload']
  assert w['requests']==254 and w['sessions']==48
  if name.endswith('methods'):
   assert w['workload_sha256']==h
  else:h=w['workload_sha256']
  for x in w['request_sources']:
   a=index[x['id']]
   assert a['session']==x['session_id'] and (a['predecessor'] or '')==(x['predecessor'] or '')
   assert a['length']==x['prompt_tokens'] and len(a['blocks'])==a['length']//PAGE
 # Each trie node includes its parent even when a block label occurs by itself twice.
 sessions={s:f's{i:03}' for i,s in enumerate(sorted({a['session'] for a in index.values()}))}
 book={};groups=collections.defaultdict(set);pages={};sizes={}
 for name,a in index.items():
  t=0;h=a['predecessor']
  while h:
   t+=1;h=index[h]['predecessor']
  s=sessions[a['session']]
  ids=[];u=0
  for label in a['blocks'][:(a['length']-1)//PAGE]:
   u=book.setdefault((u,label),len(book)+1)
   groups[u].add(s);ids.append(u)
  pages[s,t]=ids;sizes[s,t]=a['length']
 assert all(len(v)==1 for v in groups.values()) and len(pages)==254
 return pages,sizes

def count(g,side,pages,sizes):
 # All prefixes in a session are ordered by the parent chain.
 # This is enough because validated first pages are disjoint across sessions.
 records=[];births=[];counts=collections.Counter()
 for s,u in g.groupby('s'):
  any_seen=set();seen=collections.defaultdict(set);recent={};created={}
  for x in u.sort_values('t').itertuples():
   assert x.N==sizes[s,x.t]
   b=pages[s,x.t];p=set(b)
   who=getattr(x,side);status=getattr(x,side+'type')
   labels=['local_seen' if i in seen[who] else 'second' if i in any_seen else ('root' if x.t==0 else 'novel') for i in b]
   # A second endpoint has now requested a page previously used only on the other endpoint.
   hits=getattr(x,side+'local')/PAGE
   w=dict(lane=x.lane,case=x.case,side=side,s=s,t=x.t,destination=who,kind=status,pages=len(b))
   for stage in ['local_seen','second','novel','root']:
    w[stage]=labels.count(stage)
   w['consecutive']=len(p&recent.get(who,set()))
   w['longer_history']=w['local_seen']-w['consecutive']
   if x.lane=='traced':
    hit=int(hits);assert hit==hits
    assert hit<=w['local_seen'] and all(v=='local_seen' for v in labels[:hit])
    w['hit']=hit;w['unrecovered']=w['local_seen']-hit
    w['on_return']=0
    for i in b[:hit]:
     if (who,i) in created:
      w['on_return']+=1
      c=created[who,i];c['subseq_hits']+=1
      if c['first_hit']<0:c['first_hit']=x.t
    for i,a in zip(b,labels):
     if a=='second':
      e=dict(lane=x.lane,case=x.case,side=side,s=s,t=x.t,destination=who,kind=status,subseq_hits=0,first_hit=-1)
      created[who,i]=e;births.append(e)
    if side=='D':
     assert x.wire==(len(b)-hit+1)*PER_PAGE+TAIL
    else:
     n=int(x.Pext//PAGE)
     assert x.Pext==PAGE*n and x.Pget==n*PER_PAGE+(TAIL if n else 0)
     assert x.Pcalc==x.N-1-(hit+n)*PAGE
     for a in ['local_seen','second','novel','root']:
      w[a+'_GET']=labels[hit:hit+n].count(a)
      w[a+'_compute']=labels[hit+n:].count(a)
   records.append(w)
   seen[who].update(p);any_seen.update(p);recent[who]=p
  counts.update(dict(distinct=len(any_seen),duplicate=sum(map(len,seen.values()))-len(any_seen)))
 assert counts['distinct']==sum(q['root']+q['novel'] for q in records)
 assert counts['duplicate']==sum(q['second'] for q in records)
 return records,births

def main(root,folder):
 pages,sizes=read_index(root)
 base=pd.read_csv(folder/'r43_ledger.csv')
 j=pd.read_csv(folder/'r43_paths.csv')
 allrows=[];allbirths=[];summary=[]
 for x in base.itertuples():
  g=j[(j.lane==x.lane)&(j.case==x.case)].copy()
  r,a=count(g,x.side,pages,sizes);v=pd.DataFrame(r)
  absent=int(v.local_seen.sum()-x.hit_positions/PAGE)
  assert absent>=0
  if x.lane=='traced':assert absent==v.unrecovered.sum()
  assert v.novel.sum()+v.second.sum()+absent==x.need
  summary.append(dict(lane=x.lane,case=x.case,side=x.side,
    roots=v.root.sum(),net_growth=x.growth,changed=v.novel.sum()-x.growth,novel=v.novel.sum(),
    other_instance=v.second.sum(),including_first_visit=v.loc[v.kind=='new','second'].sum(),
    missing_on_return=absent,need=x.need,share=v.second.sum()/x.need,
    share_in_all_forward=v.second.sum()*PER_PAGE/x.modeled_forward_B if x.side=='D' else None))
  allrows.extend(r);allbirths.extend(a)
 z=pd.DataFrame(summary)
 f=pd.DataFrame(allbirths)
 f=f.groupby(['case','side','s','t','kind'],as_index=False).agg(pages=('subseq_hits','size'),later_hit_count=('subseq_hits','sum'),distinct_later_hits=('subseq_hits',lambda x:(x>0).sum()))
 for n,t in [('pages',pd.DataFrame(allrows)),('splits',z),('second',f)]:t.to_csv(folder/f'r43_{n}.csv',index=False)
 print(z.round(4).to_string(index=False))
 print(f.groupby('side')[['pages','later_hit_count','distinct_later_hits']].sum().to_string())

if __name__=='__main__':main(*map(Path,sys.argv[1:]))
