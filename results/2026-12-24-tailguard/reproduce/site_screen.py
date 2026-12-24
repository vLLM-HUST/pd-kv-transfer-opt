"""Conditional schedule construction for two independent local 1P1D sites.
Preserves original D service windows, batches and completions. Offline, never an online policy.
All deadlines and releases come from the D host. P supplies elapsed step spans only.
python -B site_screen.py OUT
"""
from pathlib import Path
from collections import deque
import numpy as np,pandas as pd,sys
from audit import write,ATT,PAGE,STATE
NS=10**9
CAP=172
SLOTS=16
def read(folder):
    k=['series','arm','id']
    def load(n):return pd.read_csv(folder/(n+'.csv'))
    a=load('job_events')
    s=load('service_jobs')
    r=load('rank_events')
    j=load('joined')
    p=load('plan')
    items=pd.read_csv(folder/'inflight_items.csv.gz')
    z=a.merge(s,on=k,validate='1:1').merge(j[k+['p_work','p_hit','d_hits_r0','d_hits_r1','ttft_s']],on=k,validate='1:1').merge(
        p[['id','tool_gap_s','turn','base','wire']],on='id',validate='m:1')
    assert len(z)==816 and (z.wire==z.wire_B).all() and (z.d_hits_r0==z.d_hits_r1).all()
    assert (z.W-z.p_work<=z.p_hit).all() and (z.p_hit%PAGE==0).all()
    assert (z.blocks==(z.W+PAGE-1)//PAGE+3).all()
    # Empirical additional P state groups. In the diagnostic 29 jobs held more
    # than the base destination descriptors, but none needed > 3 per extra step.
    held=j[k+['blocks']].rename(columns={'blocks':'held_observed'})
    z=z.merge(held,on=k,validate='1:1')
    z['logical']=z.blocks
    z['blocks']=z.logical+3*(z.p_steps-1)
    assert (z.blocks>=z.held_observed.fillna(0)).all()
    z['gate']=np.maximum(z.blocks,z.logical+3)
    z['p_cache_B']=z.p_hit*20480+(z.p_hit>0)*STATE
    z['d_cache_B']=z.d_hits_r0*2*ATT
    z['d_full']=(z.W+z.output+PAGE-1)//PAGE+3
    z['id_B']=(z.W+1+z.output)*4
    for rank in (0,1):
        b=r[r['rank']==rank][k+['enqueue','get','ready','service','tcp','restore','finish','wire_B']]
        z=z.merge(b.rename(columns={w:w+str(rank) for w in b if w not in k}),on=k,validate='1:1')
    assert np.max(abs(z.enqueue-np.minimum(z.enqueue0,z.enqueue1)))<2e-8
    assert np.max(abs(z.ready-np.maximum(z.ready0,z.ready1)))<2e-8
    assert (z.wire_B0+z.wire_B1==z.wire_B).all()
    return z,items
def peak(t,f,w):
    w=np.asarray(w);events=np.r_[w,-w]
    i=np.lexsort((events,np.r_[t,f]))
    return int(events[i].cumsum().max())
def add_link(g,items,remote,bw=1,rtt=.010):
    # Hypothetical compact ID protocol, one serialization queue per direction.
    # The same delays are added to the actual completions, so tool gaps are preserved.
    g=g.sort_values('start').reset_index(drop=True).copy()
    n=len(g)
    assert np.all(np.diff(g.start)>=0)
    assert np.all(np.abs(items.groupby('id').size().reindex(g.id).values-g.output.values)<.1)
    t=items.sort_values('client_ns')
    if remote:
        rate=125e6*bw
        assert rate>0
        times=t['client_ns'].to_numpy()/NS
        cum=np.arange(len(t))*4/rate
        delivered=cum+np.maximum.accumulate(times-cum)+4/rate+rtt/2
        waits=pd.Series(delivered-times).groupby(t.id.to_numpy()).max()
        # Client finish also carries completion semantics, but no extra payload.
        # Give it the maximum per-token delivery delay for that job.
        z=waits.reindex(g.id).to_numpy()
    else:z=np.zeros(n)
    g['return_extra']=z
    g['finish_model']=g.client_end+z
    prev=g.groupby('session').client_end.shift()
    dt=g.start-prev-g.tool_gap_s
    assert dt.dropna().min()>=-1e-6
    g['submit_model']=g.start+g.groupby('session').return_extra.shift().fillna(0)
    assert (g.submit_model-g.groupby('session').finish_model.shift()-g.tool_gap_s).dropna().min()>=-1e-6
    if remote:
        x=g.sort_values('submit_model')
        duration=(x.W.values+1)*4/rate
        cum=np.r_[0,np.cumsum(duration)[:-1]]
        ack=cum+np.maximum.accumulate(x.submit_model.to_numpy()-cum)+duration+rtt/2
        g['available']=pd.Series(ack,index=x.index)
    else:g['available']=g.submit_model
    assert (g.available>=g.start-1e-8).all()
    return g

class Pipe:
    def __init__(self,g,order='enqueue'):
        x=g.sort_values('enqueue').copy()
        for k in ('0','1'):
            q=x['enqueue'+k];a=x['get'+k];b=x['ready'+k]
            assert (q.diff().dropna()>=0).all() and (a>=q).all() and (a>=b.shift().fillna(0)-1e-8).all()
            x['gap'+k]=a-np.maximum(q,b.shift().fillna(0))
            assert np.max(abs(b-a-x['service'+k]))<3e-8
            assert (x['service'+k]>x['tcp'+k]).all()
        assert (x.enqueue<=x.ready).all() and (x.ready<=x.first_step).all()
        x=x.sort_values(order).reset_index(drop=True)
        self.g=x;self.order=order
        self.cols={s:x[s].to_numpy() for s in x}
        self.steps=list(zip(x.available,x.p_span,x.p_total,x.p_equal,x.p_end,x.blocks,x.gate,x.enqueue,x.ready,
                   x.enqueue0,x.enqueue1,x.gap0,x.gap1,x.service0,x.service1,x.tcp0,x.tcp1,x.wire_B0,x.wire_B1))
        self.dpeak=peak(x.enqueue,x.client_end,x.d_full)
        self.djobs=peak(x.enqueue,x.client_end,np.ones(len(x)))
        self.origin=peak(x.p_first,x.ready,x.blocks)
        assert self.dpeak+3<=CAP and self.djobs<=SLOTS
        assert (x.submit_model<300).all()
    def run(self,off=0.,tcp=0.,factor=1.,ack=.05,setup='p_span',mode='lane',gbps=1.,cost=0.,cap=CAP,detail=False):
        # Two dedicated serial receive lanes, one per model rank. The D allocation
        # interval is a subset of [old enqueue, old client completion) if feasible.
        # Until both finish AND an acknowledgement returns, P holds the whole job.
        if cap<int(self.g.gate.max()):
            return dict(feasible=False,n_late=len(self.g),worst_s=np.nan,worst_id='oversize',p_peak=np.nan,
                   p_jobs=0,d_peak=self.dpeak,d_jobs=self.djobs,p_run=np.nan,wait_memory_s=np.nan)
        pk=0;nslot=0;used=0;c=deque()
        t=rank0=rank1=0.;worst=-1e12;offender=-1;exceed=0;pauses=0;service=0
        log=[]
        for i,(rel,p,total,equal,pend,b,gate,admit,due,q0,q1,g0,g1,s0,s1,d0,d1,y0,y1) in enumerate(self.steps):
            if mode=='lane':
                h0=s0-tcp*d0;h1=s1-tcp*d1
            elif mode=='rate':
                # Keep the observed non-receipt intervals. Each independent lane
                # gets half of the nominal aggregate local bytes per second.
                h0=s0-d0+y0/(.5*gbps*1e9);h1=s1-d1+y1/(.5*gbps*1e9)
            elif mode=='local':
                h0=cost+y0/(.5*gbps*1e9);h1=cost+y1/(.5*gbps*1e9)
            else:raise ValueError(mode)
            assert h0>=0 and h1>=0
            dur=p if setup=='p_span' else total if setup=='p_total' else equal
            process=dur*factor+off
            service+=process
            begin=max(t,rel)
            while c and (c[0][0]<=begin or used+gate>cap or len(c)>=SLOTS):
                at,release=c.popleft()
                if at>begin:pauses+=at-begin;begin=at
                used-=release
            t=begin+process
            # Replay the original elapsed client-to-D setup after the new P
            # processing. No D block is requested earlier than in the real run.
            hand=max(0.,t-pend)
            e0=q0+hand;e1=q1+hand
            a0=max(e0,rank0)+g0;a1=max(e1,rank1)+g1
            rank0=a0+h0;rank1=a1+h1
            end=max(rank0,rank1)
            if c:assert c[-1][0]<=end+ack+1e-8
            assert used+gate<=cap
            c.append((end+ack,b));used+=b
            pk=max(pk,used);nslot=max(nslot,len(c))
            if end-due>worst:worst=end-due;offender=i
            if end>due+1e-6:exceed+=1
            if detail:log.append((begin,t,e0,e1,a0,a1,rank0,rank1,end,end+ack,used,end-due))
        assert pk<=cap and nslot<=SLOTS
        stats=dict(feasible=exceed==0,n_late=exceed,worst_s=worst,worst_id=self.cols['id'][offender],
                  p_peak=pk,p_jobs=nslot,d_peak=self.dpeak,d_jobs=self.djobs,p_run=service,wait_memory_s=pauses)
        if detail:
            tab=pd.DataFrame(log,columns='begin p_complete queue0 queue1 launch0 launch1 lane_end0 lane_end1 both_ready p_release p_held late'.split())
            v=pd.concat([self.g,tab],axis=1)
            assert peak(v.begin,v.p_release,v.blocks)==pk
            if stats['feasible']:
                assert (np.minimum(v.queue0,v.queue1)>=v.enqueue-1e-7).all()
                assert (v.both_ready<=v.ready+1e-6).all()
                for k in ('0','1'):
                    assert (v['launch'+k]>=v['queue'+k]-1e-7).all()
                    assert (v['launch'+k]>=v['lane_end'+k].shift().fillna(0)-1e-7).all()
            return stats,v
        return stats
    def limit(self,key,lo=0,hi=2,increasing=True,**kw):
        # increasing=True for additional per-request overhead (smaller is better).
        def ok(v):return self.run(**kw,**{key:v})['feasible']
        if not ok(lo if increasing else hi):return np.nan
        if ok(hi if increasing else lo):return hi if increasing else lo
        for r in range(25):
            m=(lo+hi)/2
            if ok(m)==increasing:lo=m
            else:hi=m
        return lo if increasing else hi

def main():
    folder=Path(sys.argv[1]);z,items=read(folder)
    origins=[];proof=[];controls=[];front=[];roll=[]
    for (series,arm),z0 in z.groupby(['series','arm']):
        both=[]
        for home,v in z0.groupby('home'):
            base=dict(series=series,arm=arm,home=home)
            it=items[(items.series==series)&(items.arm==arm)&(items.decode==home)]
            remote=home=='D1'
            a=add_link(v,it,remote)
            x=Pipe(a)
            p=x.g
            assert np.all(np.abs(np.maximum(p.ready0,p.ready1)-p.ready)<1e-8)
            assert abs(peak(p.enqueue,p.client_end,p.d_full)-x.dpeak)<1
            a0=dict(**base,n=len(p),outputs=int(p.output.sum()),last_actual=p.client_end.max(),last_if_replayed=p.finish_model.max(),
                noWAN_id_B=int(p.id_B.sum())*remote,wire_B=p.wire_B.sum(),
                p_work=p.p_work.sum(),distinct_page_work=p.planned.sum(),p_span=p.p_span.sum(),p_runner=p.p_total.sum(),
                p_cache_B=p.p_cache_B.sum(),d_cache_B=p.d_cache_B.sum(),rd0=p.service0.sum(),rd1=p.service1.sum(),
                d_peak=x.dpeak,d_jobs=x.djobs,extra_end=p.return_extra.max(),extra_submit=(p.submit_model-p.start).max(),
                first_release=(p.available-p.start).max(),original_wan=(p.wire_B.sum()/125e6))
            origins.append(a0)
            got,h=x.run(off=.25,detail=True)
            both.append((got,h))
            proof.append(h)
            for t in [0,.25,.50,.75,1]:
                front.append(dict(**base,saved=t,
                        max_setup=x.limit('off',hi=5,tcp=t),
                        max_multiplier=x.limit('factor',hi=7,tcp=t,off=.25),
                        max_release=x.limit('ack',hi=25,tcp=t,off=.25),
                        max_setup_release1=x.limit('off',hi=5,tcp=t,ack=1.2)))
            for order in ('enqueue','available','p_end'):
                u=Pipe(a,order)
                for t in (0,.25,.5,1):
                    for off in (0,.125,.25,.32,.5,.8,1):
                        r=u.run(off=off,tcp=t)
                        controls.append(dict(**base,order=order,case='scale',off=off,saved=t,ack=.05,**r))
            for up in [.25,.50,.8,1]:
                for gb in [.25,.50,.75,1.,2.,5.]:
                    r=x.run(off=up,mode='rate',gbps=gb)
                    controls.append(dict(**base,order='enqueue',case='replace',off=up,rate_GBs=gb,ack=.05,**r))
            for up in [.25,.50,.8,1]:
                controls.append(dict(**base,order='enqueue',case='threshold',off=up,
                    need_saved=x.limit('tcp',hi=1,increasing=False,off=up),
                    need_rate_GBs=x.limit('gbps',lo=.001,hi=100,increasing=False,off=up,mode='rate'),
                    need_rate_ack=x.limit('gbps',lo=.001,hi=100,increasing=False,off=up,mode='rate',ack=1.2),
                    need_rate_speed=x.limit('gbps',lo=.001,hi=100,increasing=False,off=up,mode='rate',factor=1.20),
                    ack=.05))
            for factor in (.75,1.,1.1,1.2,1.5,2):
                for ack in (0,.05,.25,.75,1.2,2.,3.):
                    for mode in ('lane','rate'):
                        r=x.run(factor=factor,ack=ack,mode=mode,gbps=1,off=.25)
                        controls.append(dict(**base,order='enqueue',case='lag_'+mode,off=.25,scale=factor,ack=ack,**r))
            for ack in (0,.05,1.2):
                for cap in (100,125,145,155,160,165,170,172):
                    r=x.run(cap=cap,ack=ack,mode='rate',gbps=1,off=.25)
                    controls.append(dict(**base,order='enqueue',case='source_room',off=.25,limit_P=cap,ack=ack,**r))
        output=z0.output.sum()
        feasible=all(g['feasible'] for g,h in both)
        end=max(h.finish_model.max() for g,h in both)
        roll.append(dict(series=series,arm=arm,success=len(z0),output=output,actual_end=z0.client_end.max(),
           success_only_tps=output/z0.client_end.max() if not(series=='diag' and arm=='B') else np.nan,feasible=feasible,
           modeled_end=end if feasible else np.nan,modeled_tps=output/end if feasible and not(series=='diag' and arm=='B') else np.nan,
           caveat='full_single_arm' if series=='pilot' and arm=='A' else 'successful_jobs_only'))
    write(origins,folder,'site_source')
    write(roll,folder,'site_roll')
    write(pd.concat(proof),folder,'site_proof')
    write(front,folder,'site_limits')
    write(controls,folder,'site_sweep')
    print(pd.DataFrame(roll).to_string(index=False))
    print(pd.DataFrame(origins).query('series=="pilot"').round(3).to_string(index=False))
    print(pd.DataFrame(front).query('series=="pilot" and arm=="A"').round(5).to_string(index=False))
if __name__=='__main__':main()