"""Two-station closed-loop screening. Free arrival, capacity, receipt and generation clocks.
Observed requests are a fixed finite workload (not a renewal or timed-window forecast).
Only root releases, usable history identities, tools, fixed outputs and static assignment imported.
"""
import sys,collections,math
from pathlib import Path
from types import SimpleNamespace as NS
from dataclasses import replace
import pandas as pd,numpy as np
from chronod import make,Cost,Clock,Generate,pages,ATT,STATE,PAGE,deque,EPS

def requests(folder,cohort='pilotA',start='A'):
 actual=pd.read_csv(folder/'joined.csv')
 avail=actual[actual.end_s.notna()&actual.output.gt(0)]
 q=avail[(avail.series=='pilot')&(avail.arm==start)]
 dates=q.groupby('session').start_s.min().to_dict()
 assert len(dates)==32
 p=pd.read_csv(folder/'plan.csv')
 if cohort not in ('all','regular'):
  r=avail[(avail.series==cohort[:-1])&(avail.arm==cohort[-1])]
  p=p[p.id.isin(r.id)].copy();assert len(p)==len(r)
  if cohort=='pilotA':assert p.target_tokens.sum()==29490
 elif cohort=='regular':
  p=p[~p.end17].copy()
  assert len(p)==1647
 out=[]
 for s,g in p.groupby('session'):
  g=g.sort_values('turn')
  first=int(g['first'].iloc[0])
  assert list(g.turn)==list(range(first,first+len(g)))
  for row in g.itertuples():
   n=int(row.W)
   hit=(n-int(row.base))//PAGE;assert hit*PAGE==n-row.base
   assert hit<=n//PAGE and row.base>0 and n>=0
   assert row.wire==STATE+2*ATT*(pages(n)-hit)
   out.append(NS(id=row.id,session=s,j=row.turn-first,n_turns=len(g),W=n,hit=hit,base=int(row.base),old_d=hit,
     d_hits_r0=hit,wire_B=row.wire,home=row.decode,output=int(row.target_tokens),gap=row.tool_gap_s,
     root=dates[s],exact=int(row.exact),turn=row.turn))
 return out

def p_cost(u,c):
 # A standalone proxy for initial prefill only. Cache read included once.
 # Isolated observed input processing <=2048 positions is flat at ~0.16 s.
 # A paged step beyond that carries 1 prior aligned chunk, then a last block.
 full=(u.work-1)//4096
 r=u.work-full*4096
 extra=1 if r>2048 else 0
 return (c.pover+c.pscale*(.165+.39*full+.35*extra))

class Producer:
 def __init__(self,sim,name,host):
  self.sim=sim;self.w=sim.clock;self.c=sim.c;self.name=name;self.host=host
  self.fifo=deque();self.inuse=0;self.closed=False;self.peak=0;self.n=0;self.busy_s=0.
  self.mult=self.c.site1_p if host else self.c.site0_p
  self.holding=set();self.pblocked=0;self.block_start=-1.
 def append(self,u):
  self.fifo.append(u);self.step()
 def step(self):
  if self.closed or not self.fifo:return
  u=self.fifo[0]
  if self.inuse+u.reserve_p>self.c.p_cap or len(self.holding)>=self.c.max_slots:
   if self.block_start<0:self.block_start=self.w.t
   return
  if self.block_start>=0:
   self.pblocked+=self.w.t-self.block_start;self.block_start=-1.
  self.closed=True;self.fifo.popleft();self.inuse+=u.reserve_p;self.holding.add(u.id)
  self.peak=max(self.peak,self.inuse);self.n+=1
  u.start_p=self.w.t
  elapsed=p_cost(u,self.c)*self.mult
  self.busy_s+=elapsed;self.w.after(elapsed,self.offer,u)
 def offer(self,u):
  self.closed=False;u.placed=self.w.t
  assert u.id in self.holding
  self.w.after(self.c.pd_post+(self.c.rtt/2 if u.cross else 0),u.dec.submit,u)
  self.step()
 def release(self,u):
  u.release_p=self.w.t;self.holding.remove(u.id);self.inuse-=u.reserve_p
  assert self.inuse>=0
  self.step()

class Decode(Generate):
 def __init__(self,sim,label,host):
  super().__init__(sim.clock,label,True)
  self.sim=sim;self.host=host
  self.backlog=deque();self.gb=0;self.history=0;self.copies=0
 def submit(self,u):
  u.pre=self.w.t
  self.backlog.append(u);self.try_admit()
 def try_admit(self):
  while self.backlog:
   u=self.backlog[0]
   if self.inuse+u.reserve_d>self.c.d_cap or self.slots>=self.c.max_slots:return
   self.backlog.popleft()
   self.slots+=1;self.inuse+=u.reserve_d
   self.capacity_max=max(self.capacity_max,self.inuse)
   u.post=self.w.t
   self.send(u)
 def did_write(self,u):
  self.copies+=1
  self.gb+=u.wire/1e9
  self.w.after(self.c.receipt,u.prod.release,u)
 def first_item(self,u):
  self.w.after(self.c.client_head,self.reply,u,True)
 def last_item(self,u):
  self.w.after(self.c.d_free,self.release,u)
  self.w.after(self.c.client_tail,self.reply,u,False)
 def release(self,u):
  self.slots-=1;self.inuse-=u.reserve_d
  assert self.inuse>=0 and self.slots>=0
  self.try_admit()
 def reply(self,u,head):
  if self.host==0:self.arrive(u,head)
  else:
   # Charge one ID on first item and the rest as a single burst after the last.
   # Only terminal count is used. Transfer does not consume another KV link.
   amount=4 if head else 4*(u.done-1)
   u.wire_reply+=amount
   if amount:self.w.channel('wan10').reserve(amount,self.w.after,self.c.rtt/2,self.arrive,u,head)
   else:self.w.after(self.c.rtt/2,self.arrive,u,head)
 def arrive(self,u,head):
  if head:u.client_first=self.w.t
  else:u.client_end=self.w.t
  if min(u.client_first,u.client_end)>=0:
   u.client_end=max(u.client_first,u.client_end)
   self.sim.end(u)

class Pair:
 """The default placement commits each session before its seed. The next release
 only observes completed predecessors. No timestamp from an earlier route is reused."""
 clock_cls=Clock
 decode_cls=Decode
 producer_cls=Producer
 def __init__(self,inputs,c=Cost(),placement='local',route=None):
  self.clock=self.clock_cls('free',c);self.c=c;self.inputs=inputs;self.placement=placement
  self.route=route or {};self.completed=0
  self.initial={};self.streams=collections.defaultdict(list);self.un=[]
  self.seeds=set()
  if placement=='central':ph=[1,1];dh=[0,0]
  elif placement=='one':ph=[1];dh=[0,0]
  elif placement=='local':ph=[0,1];dh=[0,1]
  else:raise ValueError(placement)
  self.pp=[self.producer_cls(self,'P%d'%i,h) for i,h in enumerate(ph)]
  self.dd=[self.decode_cls(self,'D%d'%i,h) for i,h in enumerate(dh)]
  for r in self.inputs:self.streams[r.session].append(r)
  for s,entries in self.streams.items():
   assert entries[0].j==0
   u=entries[0]
   h=int(u.home[1])
   p,d=self.route.get(s,(min(len(ph)-1,h),h))
   self.initial[s]=(p,d)
   self.clock.at(u.root,self.start,u)
 def start(self,r):
  w=self.clock;u=make(r);self.un.append(u)
  u.submit=w.t
  p,d=self.initial[r.session]
  u.prod=self.pp[p];u.dec=self.dd[d];u.work=r.base
  u.old_d=r.hit;u.cross=(u.prod.host!=u.dec.host)
  u.channel='wan%d%d'%(u.prod.host,u.dec.host) if u.cross else 'local%d'%u.prod.host
  u.reserve_d=pages(r.W)+3+self.c.d_reserve+self.c.d_pad
  # Reserve by planned input (not output) and a possible extra partial chunk.
  chunks=math.ceil(u.work/4096)
  u.reserve_p=pages(r.W)+3+3*max(1,chunks-1)+self.c.p_pad
  assert u.reserve_p<=self.c.p_cap and u.reserve_d<=self.c.d_cap,(u.id,u.reserve_p,u.reserve_d)
  if u.prod.host+u.dec.host>0:
   u.wire_request=4*(r.W+1)
   w.channel('wan01').reserve(u.wire_request,w.after,self.c.rtt/2,u.prod.append,u)
  else:u.prod.append(u)
 def end(self,u):
  self.completed+=1
  r=u.data
  if r.j+1<r.n_turns:
   child=self.streams[r.session][r.j+1]
   self.clock.after(child.gap+self.c.fixed_gap,self.start,child)
 def run(self):
  self.clock.pump();w=self.clock
  assert len(self.un)==len(self.inputs)==self.completed,(self.completed,len(self.un),len(self.inputs))
  assert all((not p.holding and not p.inuse and not p.fifo) for p in self.pp)
  assert all(not d.inuse and not d.backlog and not d.active and not d.slots for d in self.dd)
  assert all(x.done==x.data.output and x.done<=PAGE*self.c.d_reserve and x.submit<=x.start_p<x.placed<=x.pre<=x.post<=x.ready<=x.admit<=x.first<=x.last<=x.client_end for x in self.un)
  assert abs(sum(w.bytes.values())-sum(u.wire+u.wire_request+u.wire_reply for u in self.un))<1
  assert all(u.release_p>=u.ready for u in self.un)
  return self

def detail(sim):
 out=[]
 for u in sim.un:
  a=dict(id=u.id,session=u.data.session,index=u.data.j,out=u.data.output,home=u.data.home,P=u.prod.name,D=u.dec.label,
   work=u.work,wire=u.wire,cross=u.cross,place=u.channel,in_B=u.wire_request,out_B=u.wire_reply,
   rP=u.reserve_p,rD=u.reserve_d,TTFT=u.client_first-u.submit,elapsed=u.client_end-u.submit,
   stream=u.last-u.first,avg_gap=(u.last-u.first)/max(1,u.done-1),p_wait=u.start_p-u.submit,
   p_service=u.placed-u.start_p,d_wait=u.post-u.pre,restore=u.ready-u.post,hold=u.release_p-u.placed,
   root=u.data.root,tool=u.data.gap,turn=u.data.turn,W=u.data.W)
  for k in ['submit','start_p','placed','release_p','pre','post','ready','admit','first','last','client_first','client_end',
            'first_batch','joint','gap','step_w','writer_steps']:a[k]=getattr(u,k)
  out.append(a)
 return pd.DataFrame(out)

def summary(sim):
 U=sim.un;w=sim.clock
 total=sum(u.done for u in U);n=len(U);end=max(U,key=lambda u:u.client_end)
 response=np.array([u.client_first-u.submit for u in U])
 gap=np.array([(u.last-u.first)/max(1,u.done-1) for u in U])
 out=dict(placement=sim.placement,n=n,out=total,span=end.client_end,tps=total/end.client_end,last=end.id,
  steps=sum(d.count for d in sim.dd),entries=sum(d.joins for d in sim.dd),
  largest_batch=max(d.max_b for d in sim.dd),site0_stop=sim.dd[0].last,site1_stop=sim.dd[1].last,
  p_wait=np.mean([u.start_p-u.submit for u in U]),p_blocked=sum(p.pblocked for p in sim.pp),
  p_busy=sum(p.busy_s for p in sim.pp),d_busy=sum(d.gen_s for d in sim.dd),restore=np.mean([u.ready-u.post for u in U]),
  d_wait=np.mean([u.post-u.pre for u in U]),TTFT=response.mean(),tt90=np.quantile(response,.9),
  tt99=np.quantile(response,.99),tp90=np.quantile(gap,.9),tp99=np.quantile(gap,.99),
  maxgap99=np.quantile([u.gap for u in U],.99),Ppeak=max(p.peak for p in sim.pp),Dpeak=max(d.capacity_max for d in sim.dd),
  P1=sum(u.work for u in U if u.prod.name=='P1'),D1=sum(u.done for u in U if u.dec.label=='D1'),
  full_bytes=sum(u.wire for u in U),cross_bytes=sum(u.wire for u in U if u.cross),
  wan01=w.bytes['wan01'],wan10=w.bytes['wan10'],local0=w.bytes['local0'],local1=w.bytes['local1'])
 return out
