"""Free-arrival stress test of service placements. No measured decision or completion calendar.
Two roles or two serial independent replicas per host. In a split role, TP ranks share the
link and own ordered receive queues. Older generations, stage speed and real capacity contend.
Report model disagreement as well as the measured baseline, never as an NPU result.
"""
from dataclasses import dataclass,replace
from pathlib import Path
from collections import Counter,defaultdict,deque
from types import SimpleNamespace as NS
import math,sys,random
import pandas as pd,numpy as np
from chrono_free import Pair,Producer,Decode,pages,requests,summary,detail,p_cost
from chronod import Clock,Lane,make,Cost,STATE,ATT,PAGE
TAIL=STATE+2*ATT
GB=10**9
SMALL=1e-8

@dataclass(frozen=True)
class Settings(Cost):
    # "serial" recovers measured dependency, "tail" and "all" move stages forward.
    opening:str='serial'
    early_return:bool=False
    head_skew:float=0.
    head_sigma:float=0.
    seed:int=196
    track:bool=False
    priority:bool=True
    depth:int=1
    # two extra attention pages reserved up front, independent of actual completion
    d_reserve:int=2
    replica_step:float=.0225
    replica_p:float=1.
    replica_fixed:float=0.
    shared_local_drag:float=1.
    # admission check: reserve before a copy is started. 0 denotes no added cap.
    host_limit:int=0
    # feedback testing: if set, stop releasing new turns at this horizon, finish the rest.
    cutoff:float=math.inf

class Pipe:
    """Preemptible fair sharing within class; protected demand before eager work."""
    def __init__(self,clock,key):
        self.w=clock;self.key=key;self.rate=clock.c.wide*125e6 if key.startswith('wan') else clock.c.local*GB
        assert self.rate>0
        self.ver=0;self.t=0.;self.live={};self.running=[]
    def update(self):
        t=self.w.t
        if self.running:
            n=self.rate*(t-self.t)/len(self.running)
            assert n>=0
            for k in self.running:
                u=self.live[k];u.left-=n
                assert u.left>-.1
                if self.w.c.track and t>self.t:
                    self.w.grants.append((self.key,k,self.t,t,n,int(u.urgent),u.label))
                if not u.urgent:self.w.first_B+=n
            self.w.links_busy[self.key]+=t-self.t
        self.t=t
    def next(self):
        self.ver+=1
        self.running=[k for k,u in self.live.items() if u.urgent]
        if not self.running or not self.w.c.priority:self.running=list(self.live)
        if self.running:
            first=min(self.running,key=lambda k:self.live[k].left)
            self.w.after(max(0.,self.live[first].left)*len(self.running)/self.rate,self.finish,first,self.ver)
    def reserve(self,n,fn,*args,urgent=True,label='id'):
        assert n>0
        self.update()
        self.w.bytes[self.key]+=n
        k=self.w.stamp()
        self.live[k]=NS(left=n,fn=fn,args=args,urgent=urgent,label=label)
        if self.w.c.track:self.w.offers.append((self.key,k,self.w.t,n,label))
        self.next()
        return k
    def promote(self,k):
        if k not in self.live:return
        self.update();self.live[k].urgent=True;self.next()
    def finish(self,k,v):
        if v!=self.ver:return
        self.update();u=self.live.pop(k)
        assert abs(u.left)<.1
        self.next();u.fn(*u.args)

class Timer(Clock):
    def __init__(self,mode,c):
        super().__init__(mode,c)
        self.first_B=0.;self.grants=[];self.offers=[];self.parts=[]
        self.hp=Counter();self.mx=Counter();self.timeline=[];self.starts=Counter();self.starts_eager=0
    def channel(self,name):
        if name not in self.links:self.links[name]=Pipe(self,name)
        return self.links[name]
    def alloc(self,key,diff):
        self.hp[key]+=diff;self.mx[key]=max(self.mx[key],self.hp[key])
        assert self.hp[key]>=0
    def check(self):
        for k,link in self.links.items():
            assert not link.live and abs(self.links_busy[k]*link.rate-self.bytes[k])<2.,(k,self.links_busy[k],self.bytes[k])
        assert not any(self.hp.values())

def service(c,r,i):
    # Deterministic perturbations indexed by ID and TP rank are shared by paired policies.
    value=1.+c.head_skew*(2*i-1)
    if c.head_sigma:
        a=c.head_sigma
        q=random.Random('%d/%s/%s'%(c.seed,r.id,i))
        value*=min(6.,max(.2,math.exp(q.gauss(-a*a/2,a))))
    return value

class Receiver(Lane):
    """At most depth eager jobs *in addition* to a rank's current task.
    Local restoration and device writes remain serialized at that rank throughout.
    Pre-staged content is held in independent host memory, never treated as ready KV.
    """
    def arm(self,u):
        y=u.pieces[self.i]
        if y.started:return
        y.started=True
        b=0
        if self.c.opening=='tail':b=TAIL//2 if u.data.W%PAGE else 0
        elif self.c.opening=='all':b=u.wire//2
        else:assert self.c.opening=='serial'
        if b:self.launch(u,b,True)
    def launch(self,u,b,early):
        if not b:return
        y=u.pieces[self.i]
        m=self.w
        assert 0<b<=u.wire//2 and y.issued+b<=u.wire//2
        y.issued+=b
        first_piece=not y.parts
        diff=(b-(STATE//2 if first_piece else 0))
        views=(60 if first_piece else 0)+20*(diff//ATT)
        assert views>0 and diff%ATT==0
        n=NS(start=m.t,bytes=b,views=views,early=early,key=-1,hdr=-1.,land=-1.)
        y.parts.append(n)
        # Covers connection and producer copy through receipt of the length header.
        delay=self.c.launch+self.c.head*self.c.staging*views*service(self.c,u,self.i)+(self.c.rtt if u.cross else 0.)
        if not u.cross:delay*=self.c.shared_local_drag
        m.after(delay,self.header_arrived,u,n)
    def header_arrived(self,u,n):
        y=u.pieces[self.i];m=self.w;n.hdr=m.t
        y.prepared+=n.bytes
        u.hdr[self.i]=max(u.hdr[self.i],m.t)
        if not u.stage_done and all(x.prepared==u.wire//2 for x in u.pieces):
            u.stage_done=m.t
            if self.c.early_return:m.after(self.c.receipt,u.prod.release,u)
        n.key=m.channel(u.channel).reserve(n.bytes,self.finish_payload,u,n,urgent=y.demand>=0,
               label=u.id+'/'+str(self.i)+'/'+('part' if n.early else 'normal'))
    def finish_payload(self,u,n):
        y=u.pieces[self.i];m=self.w;n.land=m.t
        y.arrived+=n.bytes
        if y.arrived==u.wire//2:
            y.arrival=m.t
            if y.demand>=0:self.join(u)
    def join(self,u):
        y=u.pieces[self.i]
        assert self.r is u and not self.store and y.merge<0 and y.issued==u.wire//2
        assert y.arrival>=0 and y.demand>=0
        y.merge=self.w.t
        self.start_write()
    def wake(self):
        if self.r is None and self.line:
            self.r=u=self.line.popleft();u.start_lane[self.i]=self.w.t
            self.arm(u)
            self.w.after(.004,self.local_read)
        if self.c.opening!='serial':
            for j,u in enumerate(self.line):
                if j>=self.c.depth:break
                self.arm(u)
    def local_read(self):
        u=self.r;c=self.c
        y=u.pieces[self.i];y.local_start=self.w.t
        delay=c.prefix_read*c.staging*u.old_d*(1. if u.cross else c.shared_local_drag)
        self.reading=delay>0
        self.w.after(delay,self.pulled)
    def pulled(self):
        self.reading=False
        u=self.r;y=u.pieces[self.i];y.demand=self.w.t
        if y.arrived==u.wire//2:self.join(u);return
        for n in y.parts:
            if n.key>=0 and n.land<0:self.w.channel(u.channel).promote(n.key)
        self.launch(u,u.wire//2-y.issued,False)
    def rate_change(self):
        if not self.store:return
        now=self.w.t
        if now>self.begin:
            self.progress+=(now-self.begin)*self.rate
            if self.w.c.track:
                self.w.timeline.append((self.d.label,self.i,self.r.id,self.begin,now,self.rate))
        self.begin=now;self.ver+=1
        self.rate=1/(self.c.write_scale*self.c.staging*(self.c.busy if self.d.active else self.c.idle))
        if not self.r.cross:self.rate/=self.c.shared_local_drag
        self.w.after(max(0,self.r.views-self.progress)/self.rate,self.finish,self.ver)
    def finish(self,v=None):
        if v!=self.ver:return
        if self.w.c.track and self.w.t>self.begin:
            self.w.timeline.append((self.d.label,self.i,self.r.id,self.begin,self.w.t,self.rate))
        super().finish(v)

def piece():
    return NS(started=False,issued=0,prepared=0,arrived=0,merge=-1.,parts=[],local_start=-1.,
                   demand=-1.,arrival=-1.)
class Consumer(Decode):
    def __init__(self,sim,label,host):
        super().__init__(sim,label,host)
        self.mult=self.c.site1_d if host==1 else self.c.site0_d
        self.lanes=[Receiver(self,i) for i in range(2)]
    def try_admit(self):
        while self.backlog:
            u=self.backlog[0]
            if self.inuse+u.reserve_d>self.c.d_cap or self.slots>=self.c.max_slots:return
            if self.c.host_limit:
                if u.wire>self.c.host_limit:raise ValueError('single object would exceed host bound')
                if self.w.hp[u.prod.name]+u.wire>self.c.host_limit or self.w.hp[self.label]+u.wire>self.c.host_limit:return
            self.backlog.popleft()
            self.slots+=1;self.inuse+=u.reserve_d
            self.capacity_max=max(self.capacity_max,self.inuse)
            u.post=self.w.t;u.pieces=[piece(),piece()];u.stage_done=0.
            for h in [self.label,u.prod.name]:self.w.alloc(h,u.wire)
            self.send(u)
    def did_write(self,u):
        self.copies+=1;self.gb+=u.wire/1e9
        assert u.stage_done>0
        if not self.c.early_return:self.w.after(self.c.receipt,u.prod.release,u)
        for h in [self.label,u.prod.name]:self.w.alloc(h,-u.wire)
        if self.c.host_limit:
            for d in self.sim.dd:d.try_admit()
    def schedule(self):
        if self.stepping:return
        old=self.count;prev=len(self.active);s0=self.gen_s
        super().schedule()
        if self.c.track and self.count>old:
            r,w=self.busy()
            self.sim.steps.append((self.label,self.count,self.w.t,self.w.t+(self.gen_s-s0),
                                prev,r,w,tuple(u.id for u in self.active)))

class Dual(Pair):
    clock_cls=Timer
    decode_cls=Consumer
    def __init__(self,inputs,c=Settings(),placement='local',route=None):
        self.steps=[]
        super().__init__(inputs,c,placement,route)
    def end(self,u):
        self.completed+=1
        r=u.data
        if r.j+1<r.n_turns:
            child=self.streams[r.session][r.j+1]
            t=self.clock.t+child.gap+self.c.fixed_gap
            if t<self.c.cutoff:self.clock.at(t,self.start,child)
    def run(self):
        self.clock.pump()
        w=self.clock;w.check()
        assert len(self.un)==self.completed
        if math.isinf(self.c.cutoff):assert self.completed==len(self.inputs)
        assert all(not p.holding and not p.inuse and not p.fifo for p in self.pp)
        assert all(not d.inuse and not d.backlog and not d.active and not d.slots for d in self.dd)
        assert abs(sum(w.bytes.values())-sum(u.wire+u.wire_request+u.wire_reply for u in self.un))<1
        for u in self.un:
            assert u.done==u.data.output and u.done<=PAGE*self.c.d_reserve
            assert u.submit<=u.start_p<u.placed<=u.pre<=u.post<=u.ready<=u.admit<=u.first<=u.last<=u.client_end
            assert u.release_p>=u.stage_done and (self.c.early_return or u.release_p>=u.ready)
            assert all(sum(n.views for n in y.parts)==u.views for y in u.pieces)
        return self
def tally(sim):
    out=summary(sim)
    out.update(early_B=sim.clock.first_B,host_P=max(sim.clock.mx[p.name] for p in sim.pp),
        host_D=max(sim.clock.mx[d.label] for d in sim.dd),P0_busy=sim.pp[0].busy_s,
        P0_blocked=sim.pp[0].pblocked,D0_busy=sim.dd[0].gen_s,
        demand_s=sum(l.demand-l.local_start for u in sim.un for l in u.pieces),
        receive_s=sum(l.merge-l.demand for u in sim.un for l in u.pieces),
        write_s=sum(u.rdy[i]-l.merge for u in sim.un for i,l in enumerate(u.pieces)),
        ready_mean=np.mean([u.ready-u.placed for u in sim.un]),
        queue_s=np.mean([u.start_p-u.submit for u in sim.un]),P_mean=np.mean([u.placed-u.submit for u in sim.un]),
        P_req=sum(u.wire_request for u in sim.un),D_rep=sum(u.wire_reply for u in sim.un))
    return out

class Replicas:
    """Two independent TP2 complete engines at each site, deliberately one live request each.
    The site's engines can read the same logical local history with loading included in P cost.
    No concurrent batch benefit. Queue uses known session placement and no request lengths.
    """
    def __init__(self,inputs,c=Settings(),route=None,pinned=False):
        self.c=c;self.w=Timer('whole',c);self.inputs=inputs;self.route=route or {};self.pinned=pinned
        self.streams=defaultdict(list);self.workers=[None]*4
        self.queues=[deque() for _ in range(4)]
        self.un=[];self.count=0
        for r in inputs:self.streams[r.session].append(r)
        sid=Counter()
        for s,z in sorted(self.streams.items()):
            u=z[0];h=int(u.home[-1]);p,d=self.route.get(s,(h,h));assert p==d
            gx=2*h if not self.route else 2*d
            gx+=sid[d]%2 if pinned else 0
            sid[d]+=1
            if u.root<self.c.cutoff:self.w.at(u.root,self.start,u,gx)
    def start(self,r,loc):
        u=make(r);self.un.append(u);u.submit=self.w.t;u.work=r.base
        u.site=loc//2;u.loc=loc;u.wire=0;u.cross=False
        if u.site:
            u.wire_request=4*(r.W+1)
            self.w.channel('wan01').reserve(u.wire_request,self.w.after,self.c.rtt/2,self.queue,u)
        else:self.queue(u)
    def queue(self,u):
        u.arrive=self.w.t;self.queues[u.loc].append(u);self.try_more(u.loc)
    def try_more(self,g):
        while self.queues[g]:
            i=next((k for k in range(g,g+1+(not self.pinned)) if self.workers[k] is None),None)
            if i is None:return
            self.workers[i]=u=self.queues[g].popleft()
            u.worker=i;u.start_p=self.w.t
            u.reserve_p=max(pages(u.data.W)+3+3*max(1,math.ceil(u.work/4096)-1)+self.c.p_pad,
                          pages(u.data.W)+3+self.c.d_reserve+self.c.d_pad)
            assert u.reserve_p<=min(self.c.p_cap,self.c.d_cap)
            cost=self.c.replica_p*p_cost(u,self.c)*(self.c.site1_p if u.site else self.c.site0_p)
            u.p_cost=cost;u.tok=self.c.replica_step*(self.c.site1_d if u.site else self.c.site0_d)
            self.w.after(cost+self.c.replica_fixed+self.c.first_idle,self.begin,u)
    def begin(self,u):
        u.first=self.w.t
        self.w.after(self.c.client_head,self.reply,u,True)
        # Output length known only to serial service; queues/routers never inspect it.
        self.w.after(u.tok*(u.data.output-1),self.finish,u)
    def finish(self,u):
        u.done=u.data.output;u.last=self.w.t
        assert self.workers[u.worker] is u
        self.w.after(self.c.d_free,self.release,u)
        self.w.after(self.c.client_tail,self.reply,u,False)
    def release(self,u):
        self.workers[u.worker]=None;u.freed=self.w.t
        self.try_more(u.loc)
    def reply(self,u,head):
        if not u.site:self.recv(u,head);return
        n=4 if head else 4*(u.done-1)
        u.wire_reply+=n
        if n:self.w.channel('wan10').reserve(n,self.w.after,self.c.rtt/2,self.recv,u,head)
        else:self.w.after(self.c.rtt/2,self.recv,u,head)
    def recv(self,u,head):
        if head:u.client_first=self.w.t
        else:u.client_end=self.w.t
        if min(u.client_first,u.client_end)<0:return
        u.client_end=max(u.client_end,u.client_first)
        self.count+=1
        r=u.data
        if r.j+1<r.n_turns:
            child=self.streams[r.session][r.j+1]
            t=self.w.t+child.gap+self.c.fixed_gap
            if t<self.c.cutoff:self.w.at(t,self.start,child,u.loc)
    def run(self):
        self.w.pump();self.w.check()
        assert not any(self.workers) and not any(self.queues)
        assert len(self.un)==self.count
        if math.isinf(self.c.cutoff):assert self.count==len(self.inputs)
        assert sum(self.w.bytes.values())==sum(x.wire_request+x.wire_reply for x in self.un)
        return self
    def report(self):
        u=self.un;y=max(u,key=lambda x:x.client_end)
        tp=np.array([x.tok for x in u]);tt=np.array([x.client_first-x.submit for x in u])
        output=sum(x.done for x in u)
        n=len(u);avg=sum(x.start_p-x.submit for x in u)/n
        return dict(placement='pinned' if self.pinned else 'whole',n=n,out=output,span=y.client_end,tps=output/y.client_end,last=y.id,
          steps=output,entries=0,largest_batch=1,site0_stop=max([0.]+[x.last for x in u if x.site==0]),
          site1_stop=max([0.]+[x.last for x in u if x.site==1]),p_wait=avg,p_blocked=0.,p_busy=sum(x.p_cost for x in u),
          d_busy=sum(x.last-x.first for x in u),restore=0.,d_wait=0.,TTFT=tt.mean(),tt90=np.quantile(tt,.9),
          tt99=np.quantile(tt,.99),tp90=np.quantile(tp,.9),tp99=np.quantile(tp,.99),maxgap99=np.quantile(tp,.99),
          Ppeak=max(x.reserve_p for x in u),Dpeak=0,P1=sum(x.work for x in u if x.site),D1=sum(x.done for x in u if x.site),
          full_bytes=0,cross_bytes=0,wan01=self.w.bytes['wan01'],wan10=self.w.bytes['wan10'],local0=0,local1=0,
          P_req=sum(x.wire_request for x in u),D_rep=sum(x.wire_reply for x in u))
def run(g,place='local',c=Settings(),route=None):
    return (Replicas(g,c,route,place=='pinned') if place in ['pinned','whole'] else Dual(g,c,place,route)).run()
def output(sim):
    r=sim.report() if type(sim)==Replicas else tally(sim)
    z=sim.un
    gap=np.array([(x.client_end-x.client_first)/max(1,x.done-1) for x in z])
    r.update(client_tp90=np.quantile(gap,.9),client_tp99=np.quantile(gap,.99),
             wall90=np.quantile([x.client_end-x.submit for x in z],.90),
             n_last=sum(x.client_end>r['span']*.9 for x in z),
             nr_last=sum(x.done for x in z if x.client_end>r['span']*.9))
    return r
