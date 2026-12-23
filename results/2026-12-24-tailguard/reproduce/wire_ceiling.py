"""Maximum number of *observed* old-sample opportunities during receipt that a relaxed
shared bit-pipe could still reach. Not a simulator of new batch composition.
Exact binary optimization with independent EDF and maximal-demand checks.
"""
from pathlib import Path
import math,sys,heapq,collections,itertools
from dataclasses import dataclass,replace
from scipy.optimize import milp,LinearConstraint,Bounds
from scipy.sparse import coo_matrix
import pandas as pd,numpy as np
from generation_gaps import data,ID

@dataclass
class Work:
 id:str
 rel:tuple                       # earliest pull-control opportunities
 size:tuple                      # bytes
 targets:np.ndarray              # most valuable time (earliest) first, up to one credit per step
 actual:int                      # measured both landed
 header:int                      # measured both headers
 full:int                        # remaining credit at headers
 n:int                           # common or full
 refresh:int=0
def grouped(folder):
 j,r,t=data(folder);idx={}
 for x in r.itertuples():idx[x.series,x.arm,x.decode,x.id,x.rank]=x
 for (s,a),v in j.groupby(['series','arm']):
  stream=t[(t.series==s)&(t.arm==a)]
  jobs=[]
  for name,g in v.groupby('decode'):
   g=g.sort_values('first_step')
   q=stream[stream.decode==name]
   # Only earlier common requests define credited old step timestamps.
   samples={k:z.sample_ns.to_numpy() for k,z in q.groupby('id')}
   prior=set()
   for x in g.itertuples():
    h=x.both_header;d=x.both_land
    past=np.array(sorted(prior)[-x.out:],dtype=np.int64) if x.common else np.zeros(0,dtype=np.int64)
    full=(past>h).sum()
    tg=past[(past>h)&(past<=d)]
    assert np.all(tg[1:]>tg[:-1])
    if x.common:prior.update(samples[x.id])
    ranks=[idx[s,a,name,x.id,i] for i in range(2)]
    rel=tuple(m.pull_ns for m in ranks)
    b=tuple(m.wire_B for m in ranks)
    assert sum(b)==x.wire_B and b[0]==b[1] and max(rel)<h<=d
    jobs.append(Work(x.id,rel,b,tg,d,h,int(full),int(x.common)))
  yield s,a,sorted(jobs,key=lambda z:min(z.rel))

def cost(n,rate):
 # Integer ns. Base scenarios are exact. Round DOWN for the optimistic sensitivity.
 return math.floor(8*n/rate)
def tasks(jobs,rate,hold):
 return [(r,cost(b,rate),j) for j,x in enumerate(jobs) for r,b in zip(x.rel,x.size) if b>0 and (len(x.targets)>0 or hold)]
def earliest(x,rate):
 finish=0
 for r,n in sorted(zip(x.rel,x.size)):
  if n:finish=max(finish,r)+cost(n,rate)
 return finish
def edf_check(jobs,chosen,rate,hold,collect=False):
 # Selected deadline is the earliest credited sample (credit extends through later samples).
 tsk=sorted((r,int(jobs[j].targets[-chosen[j]]) if chosen[j] else jobs[j].actual,j,c)
        for r,c,j in tasks(jobs,rate,hold) if hold or chosen[j])
 records=[];late=0
 tq=collections.deque(tsk);pending=[];now=0;total=0;count=0;start=0
 while tq or pending:
  if not pending:now=max(now,tq[0][0])
  while tq and tq[0][0]<=now:
   r,e,j,n=tq.popleft();heapq.heappush(pending,(e,j,r,n))
  e,j,r,n=heapq.heappop(pending)
  a=n if not tq else min(n,tq[0][0]-now)
  assert now>=r and a>0
  if collect:records.append(dict(id=jobs[j].id,release_ns=r,deadline_ns=e,begin_ns=now,end_ns=now+a,paid_ns=a))
  now+=a;total+=a;late=max(late,now-e)
  if a<n:heapq.heappush(pending,(e,j,r,n-a))
 assert total==sum(q[-1] for q in tsk)
 return late,records

def maximize(jobs,rate,hold=False,full=False):
 # x[j,k] credits sample k and all later samples. Entries for one job are nondecreasing.
 idx=[];dct={};n=0;bounds=[]
 frozen=[]
 for j,x in enumerate(jobs):
  early=earliest(x,rate)
  tg=x.targets
  start=int(np.searchsorted(tg,early))
  n1=len(tg)-start
  idx.append((n,start,n1))
  bounds.extend([1]*n1);n+=n1
  frozen.append(replace(x,targets=tg[start:]))
 best=np.array([p[-1] for p in idx],dtype=int)
 late,rec=edf_check(jobs,best,rate,hold,full)
 if not late:return best,rec,int(best.sum()),0
 if hold and edf_check(jobs,np.zeros(len(jobs),dtype=int),rate,True)[0]:
  return None,[],int(best.sum()),0
 # Each release s and candidate deadline t supplies a demand bound for [s,t].
 # A rank is counted only if its release is >= s. If the original deadline <=t
 # and already required, no variable for that job is added a second time.
 rid=[];cid=[];val=[];rhs=[]
 def add_row(i,v,bound):
  if not len(i):
   assert bound>=0;return
  if max(v)<=1 and min(v)<0:scale=1
  else:scale=1e6
  row=len(rhs);rid.extend([row]*len(i));cid.extend(i)
  val.extend([y/scale for y in v]);rhs.append(bound/scale)
 for i,_,nx in idx:
  for k in range(nx-1):add_row([i+k,i+k+1],[1,-1],0)
 cuts=0
 work=tasks(frozen,rate,hold)
 # Ignore empty intervals and stop at the first release after which all earlier jobs
 # could have been served in full. An idle gap separates two independent subproblems.
 ws=sorted(work)
 for i,(s,_,_) in enumerate(ws):
  if i and s==ws[i-1][0]:continue
  end=s;demand=collections.Counter()
  for h in range(i,len(ws)):
   r,c,j=ws[h]
   if r>end:break
   end+=c;demand[j]+=c
  if len(demand)<2:continue
  selected=[]
  for j,c in demand.items():
   x=frozen[j];t=x.targets
   for k,e in enumerate(t):
    if e>=end:break
    selected.append((int(e),j,idx[j][0]+k))
   if hold and x.actual<end:selected.append((x.actual,j,-1))
  labels={};fixed=0
  for t,items in itertools.groupby(sorted(selected),key=lambda a:a[0]):
   for e,j,k in items:
    if k<0:
     fixed+=demand[j];labels.pop(j,None)
    elif not (hold and frozen[j].actual<=t):labels[j]=k
   budget=t-s-fixed
   if sum(demand[j] for j in labels)>budget:
    add_row(list(labels.values()),[demand[j] for j in labels],budget)
    cuts+=1
 assert cuts and n
 mat=coo_matrix((val,(rid,cid)),shape=(len(rhs),n)).tocsr()
 res=milp(c=-np.ones(n),integrality=np.ones(n),bounds=Bounds(0,1),constraints=LinearConstraint(mat,-np.inf,rhs),
           options={'mip_rel_gap':0.,'time_limit':100})
 assert res.success and res.mip_gap<=1e-7,(res.message,res.mip_gap)
 z=np.rint(res.x).astype(int)
 achieved=np.array([z[b:b+m].sum() for b,_,m in idx])
 assert achieved.sum()==-round(res.fun)
 for b,_,m in idx:assert np.all(np.diff(z[b:b+m])>=0)
 late,trace=edf_check(jobs,achieved,rate,hold,full)
 assert late==0,(rate,hold,late)
 return achieved,trace,int(best.sum()),cuts

def make(jobs,release,format,guard,aux,plan):
    out=[]
    for x in jobs:
        v=aux[x.id]
        r=tuple(v[k][release+'_ns'] for k in [0,1])
        p=plan[x.id]
        full=p['wire'];n=p['exact']
        assert full==sum(x.size)
        bytes_128=64389120+20480*128*((p['W']+127)//128-(p['W']-n)//128)
        b={'raw':full,'block128':bytes_128,'exact':64389120+20480*n,
            'state':64389120,'att':full-64389120,'half_state':full-64389120//2}[format]
        assert 0<b<=full and b%2==0
        newtg=x.targets-round(guard*1e6)
        out.append(replace(x,rel=r,size=(b//2,b//2),targets=newtg))
    return out

def grid(s,a):
    rate={'A':5,'B':1}[a]
    # Base case first. All arrival/deadline times in an arm use its D host clock.
    yield rate,'pull','raw',0
    for r in (1,2,5):
        if r!=rate:yield r,'pull','raw',0
    for t in (1,10,25,50,100,250,500):
        yield rate,'pull','raw',t
    if s=='pilot' or a=='B':
        for r in ('get','queued','post'):
            yield rate,r,'raw',0
        for f in ('block128','exact','state','att','half_state'):
            yield rate,'pull',f,0
        for r in ('get','queued','post'):
            yield rate,r,'block128',0
        for r in ('pull','get','queued','post'):
            yield rate,r,'block128',100
        for t in (-10,-1):
            # Advance both releases by this amount instead of crediting targets after receipt
            yield rate,'lead','raw',t
def main(folder):
    from generation_gaps import data
    j,r,t=data(folder)
    plan=pd.read_csv(folder/'plan.csv').set_index('id').to_dict('index')
    agg=[];pieces=[];flows=[];tt=[]
    for s,a,v in grouped(folder):
        aux={}
        for y in r[(r.series==s)&(r.arm==a)].merge(j[['series','arm','id','post_ns']],on=['series','arm','id']).to_dict('records'):
            aux.setdefault(y['id'],{})[y['rank']]=y
        M=sum(len(x.targets) for x in v)
        for x in v:
            for i,tm in enumerate(x.targets):
                tt.append(dict(series=s,arm=a,id=x.id,sample_ns=tm,credit=len(x.targets)-i))
        for i,(rate,release,fmt,lag) in enumerate(grid(s,a)):
            if release=='lead':
                g=[replace(x,rel=tuple(k+int(1e6*lag) for k in x.rel)) for x in v]
            else:g=make(v,release,fmt,lag,aux,plan)
            solo=np.array([len(x.targets)-np.searchsorted(x.targets,earliest(x,rate)) for x in g])
            result=dict(series=s,arm=a,case=i,rate=rate,release=release,fmt=fmt,guard_ms=lag,n=len(v),
                 common=sum(x.n for x in v),bytes=sum(sum(x.size) for x in g),in_flight=M,
                 solo=int(solo.sum()),lost_solo=M-int(solo.sum()))
            runs={}
            for field,hold in [('share',False),('hold',True)]:
                chosen,trace,ind,cuts=maximize(g,rate,hold,full=i==0)
                assert ind==solo.sum()
                val=-1 if chosen is None else int(chosen.sum())
                result[field]=val
                result['lost_'+field]=M-val if val>=0 else -1
                result[field+'_cuts']=cuts
                if i==0:
                    assert chosen is not None
                    runs[field]=chosen
                    for z in trace:flows.append(dict(series=s,arm=a,mode=field,**z))
            assert result['hold']<=result['share']<=result['solo']
            agg.append(result)
            if i==0:
                print('base',result,flush=True)
                for k,x in enumerate(g):
                    rec=dict(series=s,arm=a,id=x.id,common=x.n,bytes=sum(x.size),r0_ns=x.rel[0],r1_ns=x.rel[1],
                         header_ns=x.header,land_ns=x.actual,earliest_ns=earliest(x,rate),at_header=x.full,
                         drops=len(x.targets),at_land=x.full-len(x.targets),solo=solo[k],share=runs['share'][k],hold=runs['hold'][k])
                    for z in ('solo','share','hold'):
                        n=int(rec[z]);rec[z+'_cut_ns']=int(x.targets[-n]) if n else (-1 if z!='hold' else x.actual)
                    pieces.append(rec)
    for name,rows in [('summary',agg),('events',pieces),('steps',tt),('schedule',flows)]:
        pd.DataFrame(rows).to_csv(folder/('ceiling_'+name+'.csv'),index=False)
if __name__=='__main__':main(Path(sys.argv[1]))