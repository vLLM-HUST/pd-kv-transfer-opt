"""Read-only re-audit of r43. Output contains anonymized paths and numeric accounting only.
Usage: python r43_reuse.py <repo>/results <evidence-dir>
Time intervals of interest use one clock at a time. No matching on realized latency or size.
"""
import collections, json, sys
from pathlib import Path
import numpy as np
import pandas as pd
from audit import rows

PAGE, PER_PAGE, TAIL = 1024, 41943040, 64389120
OUTPUT = 'r43'
def parse(fp,fm):
 rc=[]
 for lane,path in [('timed',fp),('traced',fm)]:
  m=collections.defaultdict(dict)
  for rr in rows(path):
   z=rr['data'];k=rr['kind'];case=rr['case']
   if k=='client' and z['type']=='request_end':
    r=m[case,z['id']]
    assert z['done_signal'] and z['http_status']==200 and z['completion_tokens']==z['streamed_token_ids']
    r.update(session=z['session_id'],prev=z['predecessor'] or '',parent=bool(z['predecessor']),prompt=z['prompt_tokens'],out=z['completion_tokens'],ct=z['dispatch_s'],ct1=z['end_s'],ct0=z['offered_s'],first=z['first_s'])
   if k=='proxy':
    if z['type'] not in ['prefill_begin','prefill_end','decode_begin','decode_end','decode_first_chunk']:continue
    r=m[case,z['id']];r[z['type']]=z['monotonic_ns']*1e-9
    if z['type']=='prefill_begin': r.update(P=z['role'],ctx=z['input_tokens'])
    if z['type']=='decode_begin':r['D']=z['role']
   if k=='d_native' and z['type']=='d_paged_receive_allocated':
    r=m[case,z['request_id']]
    r.update(local=z['local_tokens'],remote=z['external_tokens'],D_n=z['instance'])
   if k=='d_native' and z['type'].startswith('d_paged_receive_'):
    r=m[case,z['request_id']]
    r[z['type'][16:]]=z['monotonic_ns']
   if k=='p_native' and z['type']=='pool_match_tokens':
    r=m[case,z['request_id']]
    r.setdefault('lookups',[]).append((z['monotonic_ns'],z['local_tokens'],z['external_tokens']))
   if k=='p_native' and z['type']=='p_chunk_dispatch':
    for uid,x,n in z['rows']:
     if n>0:m[case,uid].setdefault('dispatch',[]).append((z['dispatch_ns'],x,n))
   if k=='d_native' and z['type']=='native_transfer_submit':
    r=m[case,z['remote_request_id']];r['wire']=r.get('wire',0)+z['payload_bytes']
    r.setdefault('ranks',[]).append((z['monotonic_ns'],z['payload_bytes']))
  for (case,rid),e in m.items():rc.append(dict(lane=lane,case=case,id=rid)|e)

 return pd.DataFrame(rc)

def decode_raw(root):
 A=root/'2026-11-20-r43-native-decode-apc'
 B=root/'2026-11-20-r43-native-decode-apc-methods'
 paths=[A/'r43-events.jsonl.gz',B/'r43-method-events.jsonl.gz']
 def meta(f):return json.loads((f/'summary.json').read_text(encoding='utf-8'))
 timed=meta(A)['arms'];traced=meta(B)['cases']
 j=parse(*paths)
 checked=[]
 for (lane,case),v in j.groupby(['lane','case']):
  q=timed[case] if lane=='timed' else traced[case]['baseline']
  assert len(v)==q['request_count']==254 and v.session.nunique()==48 and v.parent.sum()==206
  assert q['output_tokens']==v.out.sum() and abs(v.ct1.max()-q['duration_s'])<0.01
  checked.append(dict(lane=lane,case=case,n=len(v),out=v.out.sum(),seconds=q['duration_s'],tps=q['throughput_tokens_s']))
 assert j.groupby('id').size().eq(6).all() and j.groupby('id').ctx.nunique().eq(1).all()
 assert (j.ctx==j.prompt).all()
 records=[]
 for u in j[j.lane=='traced'].itertuples():
  q=traced[u.case]['per_request'][u.id]
  assert u.P==q['P'] and u.D==u.D_n==q['D'] and u.out==q['output_tokens']
  b=sorted(u.dispatch)
  a=sorted(a for a in u.lookups if a[0]<=b[0][0])
  loc,ext=a[-1][1:]
  assert b[0][1]==q['P_first_computed_prefix']==loc+ext,(b[0][1],loc,ext)
  assert sum(r[2] for r in b)==q['P_computed_prompt_tokens']==u.ctx-1-loc-ext
  assert q['P_direct_GET_bytes']==q['P_direct_ADXL_bytes']
  assert len(u.ranks)==4 and u.local+u.remote==u.ctx-1
  assert u.wire==TAIL+((u.ctx-1+PAGE-1)//PAGE-u.local//PAGE)*PER_PAGE
  assert u.local%PAGE==0
  d0=(u.allocated-u.arrival)*1e-9
  d1=(u.ready-u.allocated)*1e-9
  assert abs(q['D_alloc_to_KV_ready_s']-d1)<1e-6 and abs(q['D_ingress_to_alloc_s']-d0)<1e-6
  assert abs(q['first_s']-u.first)<1e-6
  assert abs(q['route_P_HTTP_s']-u.prefill_end+u.prefill_begin)<1e-6
  records.append(dict(case=u.case,id=u.id,lane=u.lane,Plocal=loc,Pext=ext,Plk=len(a),Pcalc=q['P_computed_prompt_tokens'],
   Pget=q['P_direct_GET_bytes'],Pget_s=q['P_direct_slowest_rank_Store_s'],Pwait=q['P_scheduler_queue_s'],
   Pservice=q['P_elapsed_dispatch_to_retain_s'],Dqueue=d0,Drestore=d1,Dsubmit=(max(x[0] for x in u.ranks)-u.allocated)*1e-9,
   Dafter=(u.ready-max(x[0] for x in u.ranks))*1e-9,Dother=u.decode_first_chunk-u.decode_begin-d0-d1))
 return j.merge(pd.DataFrame(records),how='left',on=['case','id','lane'],validate='1:1'),pd.DataFrame(checked)

def paths(j):
 out=[]
 names={k:f's{i:03}' for i,k in enumerate(sorted(j.session.unique()))}
 for (lane,case),v in j.groupby(['lane','case']):
  zero=v.prefill_begin.min()
  for key,chain in v.groupby('session'):
   a=list(chain.sort_values('ct').itertuples(index=False))
   for k,r in enumerate(a):
    assert r.prev==(a[k-1].id if k else '')
    if k: assert a[k-1].ct1<=r.ct and a[k-1].decode_end<=r.prefill_begin
    e=dict(lane=lane,case=case,s=names[key],t=k,n=len(a),N=r.ctx,out=r.out,P=r.P,D=r.D,
           client=r.ct,finish=r.ct1,TTFT=r.first-r.ct,gap=r.ct-a[k-1].ct1 if k else 0.,
           PS=r.prefill_begin-zero,PE=r.prefill_end-zero,DS=r.decode_begin-zero,DE=r.decode_end-zero,
           Ptime=r.prefill_end-r.prefill_begin,Dfirst=r.decode_first_chunk-r.decode_begin,Drun=r.decode_end-r.decode_first_chunk,
           Dlocal=r.local,Dext=r.remote,wire=r.wire)
    for f in ['Plocal','Pext','Pcalc','Pget','Pget_s','Pwait','Pservice','Dqueue','Drestore','Dsubmit','Dafter','Dother']:
     e[f]=getattr(r,f)
    for f in ['P','D']:
     now=getattr(r,f)
     last=[l for l in range(k) if getattr(a[l],f)==now]
     old=a[last[-1]] if last else None
     age=k-last[-1] if last else 0
     t='root' if not k else 'new' if not last else 'adj' if age==1 else 'earlier'
     e[f+'type']=t;e[f+'visits']=len(last);e[f+'age']=age
     e[f+'prior']=old.ctx-1 if old else 0
     e[f+'next']=sum(getattr(b,f)==now for b in a[k+1:])
     e[f+'reused']=sum(getattr(b,f)==now and getattr(b,'local' if f=='D' else 'Plocal')>0 for b in a[k+1:])
     end='decode_end' if f=='D' else 'prefill_end'
     start='decode_begin' if f=='D' else 'prefill_begin'
     e[f+'gap']=getattr(r,start)-getattr(old,end) if old else 0.
     if old:
      q=v[(v[f]==now)&(v[start]>getattr(old,end))&(v[start]<getattr(r,start))]
      e[f+'intervening']=q.ctx.sum()-len(q);e[f+'others']=len(q)
     else:e[f+'intervening']=e[f+'others']=0
    out.append(e)
 z=pd.DataFrame(out)
 for f in ['P','D']:
  z[f+'gap']=z[f+'gap'].round(9)
 z['client_rest']=z.TTFT-z.Ptime-z.Dfirst
 return z

def identities(root,z):
 # This is a length identity. Unlike a counterfactual estimator, it never assumes a
 # conservative append-only stream nor can it measure how often old contents changed.
 meta=json.loads((root/'2026-11-20-r43-native-decode-apc'/'summary.json').read_text('utf-8'))['arms']
 answer=[]
 for (lane,case),u in z.groupby(['lane','case']):
  length=(u.N-1)//PAGE
  sub=u.t>0
  assert ((u.N-1)%PAGE>0).all() and (u.groupby('s').N.diff().dropna()>0).all()
  for f in ('P','D'):
   if lane=='traced':
    hit=u[f+'local'].sum();ext=u[f+'ext'].sum()
    compute=u.Pcalc.sum() if f=='P' else len(u)
    assert ((u[f+'prior']//PAGE)*PAGE>=u[f+'local']).all()
   else:
    q=meta[case][f+'_prompt_token_sources']
    hit=q['local_cache_hit'];ext=q['external_kv_transfer'];compute=q['local_compute']
   assert hit%PAGE==0 and hit+ext+compute==u.N.sum()-(len(u) if f=='P' else 0)
   prior=u[f+'prior']//PAGE
   r=length[~sub].sum()
   last=length[u.t==u.n-1].sum()
   end=length.loc[u.groupby(['s',f],sort=False).t.idxmax()].sum()
   second=end-last
   other=prior.sum()-int(hit//PAGE)
   need=length[sub].sum()-int(hit//PAGE)
   assert length.sum()-prior.sum()==end and need==last-r+second+other
   row=dict(lane=lane,case=case,side=f,roots=r,growth=last-r,second=second,
    residual=other,need=need,first_other_instances=(u[f+'type']=='new').sum(),
    second_fraction=second/need,hit_positions=hit,ext_positions=ext,compute_positions=compute,
    initial_second_pages=length[u[f+'type']=='new'].sum())
   if f=='D':
    assert ext==u.N.sum()-len(u)-hit
    # Non-aligned tail per request. Observed native bytes only in profiling.
    row['modeled_forward_B']=need*PER_PAGE+sub.sum()*(PER_PAGE+TAIL)
    if lane=='traced':
     row['native_forward_B']=u.loc[sub,'wire'].sum()
     assert row['native_forward_B']==row['modeled_forward_B']
   answer.append(row)
 return pd.DataFrame(answer)

def main(root,folder):
 j,checked=decode_raw(root)
 z=paths(j)
 d=identities(root,z)
 for key,w in [('rates',checked),('paths',z),('ledger',d)]:
  w.to_csv(folder/f'{OUTPUT}_{key}.csv',index=False,float_format='%.9f')
 print(checked.to_string(index=False))
 m=z[z.lane=='traced']
 for f in ['P','D']:
  print(m.groupby(f+'type').agg(n=('t','size'),hits=(f+'local',lambda x:(x>0).sum()),local=(f+'local','sum'),ext=(f+'ext','sum'),get=('Pget','sum'),forward=('wire','sum')).to_string())

if __name__=='__main__': main(*map(Path,sys.argv[1:]))
