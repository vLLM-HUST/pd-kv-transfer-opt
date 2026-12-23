"""Event-clock stress test. One producer-customer pair per site (or centralized roles).
Durations in seconds. Burst clipping, A/B and diagnostic series belong to the observed traces.
Modes 'calendar' and 'queued' use specified measured events to test downstream logic only.
In 'free', no per-query durations, future releases, or oracle output-length features are fed to
the routing/queuing code. A generator knows when to emit the terminal flag. No failure injection.
"""
import sys,heapq,math,collections,itertools
from dataclasses import dataclass,replace
from pathlib import Path
from types import SimpleNamespace as NS
import numpy as np
import pandas as pd
from audit import ATT,STATE,PAGE,rows
from site_screen import read as merge_tables
from collections import deque
assert PAGE==2048 and ATT==20971520 and STATE==64389120
J=['series','arm','home','id']
EPS=1e-9

@dataclass(frozen=True)
class Cost:
 # Entry delay before the first step begins and service time of step including dispatch.
 ready_idle:float=.017
 ready_busy:float=.032
 first_idle:float=.040
 first_busy:float=.042
 client_head:float=.062
 client_tail:float=.018
 # Per-sample service by current members, including delays between samples.
 solo:float=.0175
 extra:float=.00155
 extra3:float=.00075
 writer:float=.00535
 reader:float=.014
 # Wall seconds per destination view with and without outstanding generation.
 busy:float=.018
 idle:float=.002
 # Upstream terms used without any per-query dates.
 local:float=1.0             # aggregate GB/s, independent of WAN
 wide:float=1.0              # aggregate Gbps per direction
 rtt:float=.010
 prefix_read:float=.003     # seconds per rank and hit page
 head:float=.004            # seconds per source view THROUGH header (incl D2H)
 launch:float=.006
 pscale:float=1.
 pover:float=.25
 pd_post:float=.1
 receipt:float=.40
 edge_idle:float=0.
 p_cap:int=172
 d_cap:int=172
 d_reserve:int=1
 d_pad:int=0
 p_pad:int=0
 d_free:float=.018
 site0_p:float=1.
 site1_p:float=1.
 site0_d:float=1.
 site1_d:float=1.
 staging:float=1.0        # changes read, header and write together, not P compute
 write_overlap:float=1.0 # paid slowdown of decode during copy
 write_scale:float=1.0
 local_rate_cap:float=0.
 load_p2d:float=1.0
 max_slots:int=16
 fixed_gap:float=.004
 tick_limit:float=1e7

def pages(x):return (x+PAGE-1)//PAGE

def prepared(folder):
 z,t=merge_tables(folder)
 obs=pd.read_csv(folder/'inflight_jobs.csv').rename(columns=dict(decode='home'))
 z=z.merge(obs[J+['first_item_ns','last_item_ns','first_step','last_step','client_first_ns']],on=J,suffixes=['','_idx'],validate='1:1')
 z['real_first']=z.first_item_ns/1e9;z['real_last']=z.last_item_ns/1e9
 z['real_client_first']=z.client_first_ns/1e9
 rows0=pd.read_csv(folder/'rank_events.csv')
 k=J+['rank'];rows0=rows0.sort_values(k[:3]+['rank','enqueue']).copy()
 rows0['gap']=rows0['get']-np.maximum(rows0.enqueue,rows0.groupby(k[:3]+['rank']).ready.shift().fillna(0))
 assert (rows0.gap>=0).all()
 index={(v.series,v.arm,v.home,v.id,v.rank):v for v in rows0.itertuples()}
 z['obs']=list(zip(*[[index[x.series,x.arm,x.home,x.id,r] for x in z.itertuples()] for r in (0,1)]))
 b=t[t['item']==1].rename(columns={'decode':'home'})[J+['size']]
 z=z.merge(b,on=J,validate='1:1')
 assert (z.last_step-z.first_step_idx+1==z.output).all()
 return z

class Clock:
 def __init__(self,mode,cost):
  self.mode=mode;self.c=cost;self.t=0.
  self.queue=[];self.count=itertools.count()
  self.traffic={};self.links={};self.serial=itertools.count()
  self.peek={};self.calls={};self.last={};self.eng=[]
  self.busy_time=collections.defaultdict(float);self.bytes=collections.defaultdict(float)
  self.intervals=[];self.notes=[];self.links_busy=collections.Counter()
 def at(self,t,m,*args):
  assert t>=self.t-1e-7,(self.t,t,m)
  heapq.heappush(self.queue,(max(self.t,t),next(self.count),m,args))
 def after(self,t,m,*args):self.at(self.t+t,m,*args)
 def channel(self,name):
  if name not in self.links:
   self.links[name]=Pool(self,name,self.c.wide*125e6 if name.startswith('wan') else self.c.local*1e9)
  return self.links[name]
 def pump(self):
  while self.queue:
   self.t,_,m,args=heapq.heappop(self.queue)
   assert self.t<self.c.tick_limit
   m(*args)
  for u in self.links.values():assert not u.live
 def stamp(self):return next(self.serial)

class Pool:
 """Fluid processor sharing. Invalidate and recompute completion at rate changes."""
 def __init__(self,clock,name,budget):
  self.w=clock;self.name=name;self.budget=budget;self.live={};self.t=0.;self.version=0
 def update(self):
  now=self.w.t
  if self.live:
   step=(now-self.t)*self.rate
   for a in self.live.values():a[0]=max(0.,a[0]-step)
   self.w.links_busy[self.name]+=now-self.t
  self.t=now
 def reserve(self,n,m,*args):
  self.update()
  self.w.bytes[self.name]+=n
  self.live[self.w.stamp()]=[n,m,args];self.next()
 def next(self):
  self.version+=1
  if self.live:
   self.rate=self.budget/len(self.live)
   if self.w.c.local_rate_cap and not self.name.startswith('wan'):self.rate=min(self.rate,self.w.c.local_rate_cap*1e9)
   k=min(self.live,key=lambda z:self.live[z][0])
   self.w.after(self.live[k][0]/self.rate,self.finish,k,self.version)
 def finish(self,k,v):
  if v!=self.version:return
  self.update()
  n,m,args=self.live.pop(k)
  assert n<.1,(self.name,k,n)
  self.next();m(*args)

class Lane:
 def __init__(self,d,i):
  self.d=d;self.c=d.c;self.w=d.w;self.i=i;self.line=deque()
  self.reading=False;self.store=False;self.r=None;self.ver=0;self.dept=0.;self.total=0
 def put(self,u):
  self.line.append(u);self.wake()
 def wake(self):
  if self.r is not None or not self.line:return
  self.r=u=self.line.popleft()
  c=self.c;now=self.w.t;u.start_lane[self.i]=now
  if self.w.mode.startswith('queued'):
   a=u.data.obs[self.i]
   self.w.after(a.gap,self.start_read,a.restore,a.launch+a.first,a.tcp)
  else:
   # Local GET consumes only the receiver's old full pages. End-of-header price
   # includes all source staging. Transmission is a distinct service.
   self.w.after(.004,self.start_read,c.prefix_read*c.staging*u.old_d,
       c.launch+c.head*c.staging*u.views+(c.rtt if u.cross else 0.),None)
 def start_read(self,read,header,tcp):
  self.reading=read>0
  self.w.after(read,self.after_read,header,tcp)
 def after_read(self,header,tcp):
  self.reading=False;self.w.after(header,self.after_header,tcp)
 def after_header(self,tcp):
  u=self.r;u.hdr[self.i]=self.w.t
  if tcp is not None:self.w.after(tcp,self.start_write)
  else:self.w.channel(u.channel).reserve(u.wire/2,self.start_write)
 def start_write(self):
  u=self.r;u.land[self.i]=self.w.t
  self.store=True;self.begin=self.w.t
  self.progress=0.
  if self.w.mode=='queued_fixed':self.w.after(u.data.obs[self.i].finish,self.finish)
  else:self.rate_change()
 def rate_change(self):
  if not self.store or self.w.mode=='queued_fixed':return
  now=self.w.t
  if now>self.begin:self.progress+=(now-self.begin)*self.rate
  self.begin=now;self.ver+=1
  self.rate=1/(self.c.write_scale*self.c.staging*(self.c.busy if self.d.active else self.c.idle))
  self.w.after(max(0,self.r.views-self.progress)/self.rate,self.finish,self.ver)
 def finish(self,v=None):
  if v is not None and v!=self.ver:return
  u=self.r;u.rdy[self.i]=self.w.t
  self.store=False;self.total+=1;self.r=None
  if min(u.rdy)>=0:self.d.ready(u)
  self.wake()

def make(data):
 return NS(id=data.id,data=data,old_d=data.d_hits_r0,wire=int(data.wire_B),views=int(60+20*((data.wire_B-STATE)//(2*ATT))),
    start_lane=[-1.,-1.],land=[-1.,-1.],hdr=[-1.,-1.],rdy=[-1.,-1.],done=0,first=-1.,last=-1.,first_batch=0,
    gap=0.,joint=0,ready=-1.,lapse=0.,cross=False,generated=0,client_first=-1.,client_end=-1.,finish_data=0.,
    post=-1.,pre=-1.,start_p=-1.,release_p=-1.,admit=-1.,placed=-1.,wire_request=0.,wire_reply=0.,step_w=0.,
    writer_steps=0,blocked=False)

class Generate:
 def __init__(self,clock,label,controlled=False):
  self.w=clock;self.c=clock.c;self.label=label;self.controlled=controlled
  self.lanes=[Lane(self,i) for i in range(2)]
  self.active=[];self.taking=deque();self.stepping=False;self.count=0;self.starts=0;self.joins=0;self.max_b=0
  self.times=collections.Counter();self.occ=[0,0]
  self.until=0.;self.last=-1.;self.first=1e99;self.gen_s=0.;self.item_sum=0
  self.admitted=deque();self.inuse=0;self.capacity_max=0;self.slots=0;self.virt=0
  self.mult=self.c.site1_d if label=='D1' else self.c.site0_d
  assert self.mult>0
 def send(self,u):
  for lane in self.lanes:lane.put(u)
 def count_only(self,w,k):
  self.occ[w]+=k
  assert 0<=self.occ[w]<=2
 def busy(self):
  if self.w.mode=='calendar':return self.occ
  return sum(l.reading for l in self.lanes),sum(l.store for l in self.lanes)
 def changed(self):
  for worker in self.lanes:worker.rate_change()
 def ready(self,u):
  u.ready=self.w.t
  if self.controlled:self.did_write(u)
  self.w.after(self.c.ready_busy if self.active else self.c.ready_idle,self.add,u)
 def add(self,u):
  self.taking.append(u);self.schedule()
 def schedule(self):
  if self.stepping:return
  was=bool(self.active)
  new=bool(self.taking)
  # At most one admission with positive work in one observed native iteration.
  if new:
   x=self.taking.popleft()
   assert x.ready<=self.w.t
   self.active.append(x);self.starts+=1;self.joins+=int(was)
  if not self.active:return
  if not was:self.changed()
  n=len(self.active);self.max_b=max(self.max_b,n)
  r,w=self.busy()
  c=self.c
  if new:
   x.first_batch=n;x.admit=self.w.t
   dt=(c.first_busy if was else c.first_idle)+max(0,n-2)*c.extra
  else:dt=c.solo+(n-1)*c.extra+max(0,n-2)*c.extra3
  dt=dt*self.mult+c.write_overlap*(c.writer*w+c.reader*r)
  self.stepping=True;self.gen_s+=dt;self.count+=1;self.item_sum+=n
  self.times[(n,r,w,new)]+=dt
  for x in self.active:
   x.step_w+=dt
   if w:x.writer_steps+=1
  assert n>0 and (n<=c.max_slots or not self.controlled)
  self.w.after(dt,self.complete_step)
 def complete_step(self):
  self.stepping=False;now=self.w.t;survive=[]
  for u in self.active:
   if u.done==0:
    u.first=now;self.first=min(self.first,now);self.first_item(u)
   else:u.gap=max(u.gap,now-u.last)
   u.last=now
   u.joint+=int(len(self.active)>1)
   u.done+=1
   # output is private to this generator. Only terminal is revealed to the rest.
   if u.done==u.data.output:self.last_item(u)
   else:survive.append(u)
  self.active=survive;self.last=now
  if not self.active:self.changed()
  self.schedule()
 def first_item(self,u):
  u.client_first=self.w.t+self.c.client_head
 def last_item(self,u):
  u.client_end=self.w.t+self.c.client_tail

def anchored(g,cost,mode):
 w=Clock(mode,cost)
 g=g.sort_values(['home','enqueue'])
 a={h:Generate(w,h) for h in g.home.unique()}
 un=[]
 for row in g.itertuples(index=False):
  u=make(row);d=a[row.home];un.append(u)
  if mode=='calendar':
   for i,o in enumerate(row.obs):
    for stage,start,stop in [(0,o.get,o.destination),(1,o.land,o.ready)]:
     w.at(start,d.count_only,stage,1);w.at(stop,d.count_only,stage,-1)
   w.at(row.ready,d.ready,u)
  else:
   for i,o in enumerate(row.obs):w.at(o.enqueue,d.lanes[i].put,u)
 w.pump()
 assert all(x.done==x.data.output and x.first>=x.ready>=0 for x in un)
 v=[]
 for u in un:
  x=u.data
  v.append(dict(series=x.series,arm=x.arm,home=x.home,id=x.id,mode=mode,out=u.done,
    ref_entry=x.size,entry=u.first_batch,ref_first=x.real_first,first=u.first,ref_last=x.real_last,last=u.last,
    ref_ready=x.ready,ready=u.ready,ref_end=x.client_end,client_end=u.client_end,
    ref_restore=x.ready-x.enqueue,restore=u.ready-x.enqueue,ref_stream=x.real_last-x.real_first,stream=u.last-u.first,
    gap=u.gap,actual_steps=x.last_step+1,model_steps=a[x.home].count,max_batch=a[x.home].max_b))
 return pd.DataFrame(v)

def checks(data):
 result=[]
 for (ss,arm),g in data.groupby(['series','arm']):
  for mode in ['calendar','queued_fixed','queued']:
   v=anchored(g,Cost(),mode)
   result.append(v)
 return pd.concat(result,ignore_index=True)
def roll(v):
 a=[]
 for key,z in v.groupby(['series','arm','mode','home']):
  r=dict(zip(['series','arm','mode','home'],key))
  r.update(n=len(z),out=z.out.sum(),ref_last=z.ref_end.max(),model_last=z.client_end.max(),last_err_pct=100*(z.client_end.max()/z.ref_end.max()-1),
   ref_steps=z.actual_steps.max(),steps=z.model_steps.max(),err_pct=100*(z.model_steps.max()/z.actual_steps.max()-1),
   ref_entries=(z.ref_entry>1).sum(),joins=(z.entry>1).sum(),same_entry=((z.ref_entry>1)==(z.entry>1)).mean(),max_batch=z.max_batch.max())
  for f in ['ready','first','last','stream']:
   x=z[f]-z['ref_'+f];r[f+'_err']=x.mean();r[f+'_mae']=x.abs().mean();r[f+'_ae90']=x.abs().quantile(.9)
  r['avg_abs_restore']=(z.restore-z.ref_restore).abs().sum()/z.ref_restore.sum()
  a.append(r)
 return pd.DataFrame(a)

if __name__=='__main__':
 root=Path(sys.argv[1]);z=prepared(root);v=checks(z);a=roll(v)
 print(a[['series','arm','mode','home','ref_steps','steps','err_pct','ref_entries','joins','same_entry','ready_mae','last_mae','last_err_pct','max_batch']].round(3).to_string(index=False))
 assert v.loc[v['mode']=='queued_fixed','ready'].sub(v.loc[v['mode']=='queued_fixed','ref_ready']).abs().max()<1e-6
 for k,p in [('anchor',v),('summary',a)]:p.to_csv(root/f'clock_{k}.csv',index=False,float_format='%.8f')
