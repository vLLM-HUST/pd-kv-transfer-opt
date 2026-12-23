"""Conditional test for an alternative deployment with no inter-site KV.

All variants use three TP2 instances, one remote and two near. Each serves only one whole
request at a time. Reverse links, relay decode and mixed batches are deliberately absent.
Complete successful sequences are a fixed-work diagnostic, not a 300 s replay of a new
engine. Client is near. All copies in a site may load their own shared earlier state.
"""
from collections import Counter,defaultdict,namedtuple
from dataclasses import dataclass
from pathlib import Path
from heapq import heappush,heappop,heapify
import sys,random,math,hashlib
import numpy as np,pandas as pd
from audit import write,STATE,PAGE,ATT
from placement import load
from functools import lru_cache
COLD=2*ATT/PAGE
GB=1e9
SEED=216
COHORT=['pilot_A','pilot_B','diag_A','common3','plan','no_end17']
# Avoid any data from after the current turn in the route picker.
Item=namedtuple('Item','id W gaps outputs grid exact gprefix eprefix end17')
@dataclass(frozen=True)
class Site:
    p:float=8000.         # new prefill positions per second BEFORE fixed overhead
    d:float=22.5          # ms per output position
    fixed:float=.25       # seconds per request, including local load unless a separate read model is used
    r:float=0             # if positive, additionally charge B/(r GB/s) for a previously stored prefix
    fast_p:float=1.       # remote prefill rate multiplier
    slow_d:float=1.       # remote output time multiplier
    rule:str='grid'
    net:float=1.          # Gbps, one active request consumes the link
    rtt:float=.010
    K:int=11              # sessions assigned to remote at warm-up
    steal:float=-1.       # never switch for negative value. 0 = switch immediately if idle
    seek:float=0.         # fixed wait before idle recovery
    def change(self,**x):return Site(**(self.__dict__|x))

def datasets(folder):
    data=load(folder)
    episodes=[]
    for s,b in sorted(data.items()):
        chain=[]
        for t in b:
            r=t.row
            grid=t.grid
            exact=tuple(max(u,v) for u,v in zip(grid,t.exact))
            assert r.W-max(grid)==r.base and r.W-max(exact)==r.exact
            chain.append(Item(r.id,r.W,r.tool_gap_s,r.target_tokens,r.base,r.exact,grid,exact,r.end17))
        eos=[i for i,r in enumerate(chain) if r.end17]
        assert not eos or eos==[len(chain)-1]
        episodes.append((s,chain))
    all_sessions=dict(episodes)
    work={}
    d=pd.read_csv(folder/'joined.csv')
    for series,arm in [('pilot','A'),('pilot','B'),('diag','A')]:
        g=d[(d.series==series)&(d.arm==arm)]
        pieces=[]
        for s,a in g.groupby('session'):
            items=all_sessions[s][:len(a)]
            assert set(b.id for b in items)==set(a.id)
            pieces.append((s,a.start_s.min(),items))
        assert len(pieces)==32
        work[series+'_'+arm]=(pieces,g.end_s.max(),g.ttft_s.quantile(.9),g.wire_B.sum())
    a=work['pilot_A']
    first3=[(s,t,b[:3]) for s,t,b in a[0] if len(b)>=3]
    assert len(first3)==31 and all(len(b)==3 for s,t,b in first3)
    g=d[(d.series=='pilot') & (d.arm=='A')& d.id.isin([e.id for s,t,b in first3 for e in b])]
    work['common3']=(first3,g.end_s.max(),g.ttft_s.quantile(.9),g.wire_B.sum())
    for name in ('plan','no_end17'):
        allc=[(s,t,[i for i in all_sessions[s] if name=='plan' or not i.end17]) for s,t,b in a[0]]
        work[name]=(allc,None,None,None)
    return work

def order(seed,N):
    rng=random.Random(int(seed));q=list(range(N));rng.shuffle(q);return q
def assign(seed,N,K):
    z=order(seed,N)
    return frozenset(z[:K])

def account(g,m,c):
    # Pre-scan to obtain necessary capacity conditions. Duration of the serial stages.
    n=[0,0];p=[0,0];d=[0,0];b=[0,0];read=[0,0];latest=0;newpages=[0,0]
    for j,(s,at,chain) in enumerate(g):
        h=int(j in m)
        for k,i in enumerate(chain):
            if k:at+=i.gaps
            w=i.grid if c.rule=='grid' else i.exact
            r=(i.W-w)*COLD+(STATE if i.W>w else 0)
            n[h]+=1;p[h]+=w;d[h]+=i.outputs;read[h]+=r
            if h:
                b[h]+=4*(i.W+1+i.outputs)
                at+=c.rtt+4*(i.W+1+i.outputs)*8/(GB*c.net)
            at+=c.fixed+w/(c.p*(c.fast_p if h else 1))+i.outputs*c.d*(c.slow_d if h else 1)/1000+(r/(GB*c.r) if c.r else 0)
        latest=max(latest,at)
    busy=[p[h]/(c.p*(c.fast_p if h else 1))+d[h]*c.d*(c.slow_d if h else 1)/1000+n[h]*(c.fixed+(c.rtt if h else 0))+
          b[h]*8/(GB*c.net)+(read[h]/(GB*c.r) if c.r else 0) for h in [0,1]]
    return dict(n_remote=n[1],p_remote=p[1],out_remote=d[1],read_remote=read[1],ID_B=b[1],
                busy_near=busy[0],busy_far=busy[1],chain_floor=latest,
                floor=max(latest,busy[0]/2,busy[1]),busy_total=sum(busy))

def run(g,m,c,record=False,verify=False,stop=math.inf):
    # Two first-in first-out queues and at most one outstanding turn per session.
    # Server 2 is remote, 0/1 share a local cache and queue. One engine never interleaves requests.
    # For an idle engine a comparison with a cold switch is optional. No output lengths in dispatch.
    N=len(g)
    avail=[0.,0.,0.];loc=[int(j in m) for j in range(N)]
    # At a session's next release all its previous actions are complete.
    coins=[[h] for h in loc]
    pending=[[],[]]
    arrivals=[(t,j,0) for j,(s,t,_) in enumerate(g) if t<stop]
    heapify(arrivals)
    out=[];wait=[];seen=[];ends=[]
    trials=0;clock=0.;work=0;added=0;traffic=0;far=0;served=0;outputs=0
    busy=[0.]*3;latest=0;slow=[];route=0
    dcount=0.;orig=0;read_B=0
    while arrivals or pending[0] or pending[1]:
        trials+=1
        if trials>100000:raise RuntimeError('iteration')
        while arrivals and arrivals[0][0]<=clock+1.e-9:
            a,j,k=heappop(arrivals)
            heappush(pending[loc[j]],(a,j,k))
        devs=[u for u in (0,1,2) if avail[u]<=clock+1.e-9]
        def candidate(q,h):
            a,j,k=q
            r=g[j][2][k]
            pref=r.gprefix if c.rule=='grid' else r.eprefix
            clean=r.grid if c.rule=='grid' else r.exact
            if c.steal<0:
                gap=clean
                assert h==loc[j]
            else:
                assert len(coins[j])==len(pref)
                gap=r.W-max((v for v,z in zip(pref,coins[j]) if z==h),default=0)
            assert 0<=clean<=gap<=r.W
            return gap,clean
        def transfer(now,u,q):
            nonlocal work,added,traffic,far,served,outputs,latest,route,dcount,orig,read_B
            a,j,k=q;h=int(u==2)
            e=g[j][2][k]
            miss,clean=candidate(q,h)
            # Reserve the device throughout the client-to-remote request/response.
            size=(e.W+1+e.outputs)*4 if h else 0
            req_B=4*(e.W+1) if h else 0
            t_net=(c.rtt if h else 0)+size*8/(GB*c.net)
            read=(e.W-miss)*COLD+(STATE if e.W>miss else 0)
            first=now+c.fixed+miss/(c.p*(c.fast_p if h else 1))+(read/(GB*c.r) if c.r else 0)
            tok=c.d*(c.slow_d if h else 1)/1000
            done=first+e.outputs*tok+t_net
            first+=tok+(c.rtt if h else 0)+(req_B+(4 if h else 0))*8/(GB*c.net)
            tt=first-a
            work+=miss;orig+=clean;added+=miss-clean;traffic+=size;read_B+=read;far+=h
            served+=1;outputs+=e.outputs;dcount+=tok*e.outputs
            latest=max(latest,a);wait.append(tt);slow.append(tok*1000);ends.append(done)
            assert a<=now+2.e-9 and first<=done+1.e-9 and avail[u]<=now+1e-9
            avail[u]=done;busy[u]+=done-now
            if loc[j]!=h:route+=1
            loc[j]=h;coins[j].append(h)
            if k+1<len(g[j][2]):
                start=done+g[j][2][k+1].gaps
                if start<stop:heappush(arrivals,(start,j,k+1))
            if record or verify:
                out.append(dict(id=e.id,site=h,worker=u,submit=a,start=now,first=first,end=done,
                             wait=tt,work=miss,extra=miss-clean,read_B=read,ID_B=size))
        # An idle server always chooses its own queue before any cross-site work.
        for u in devs[:]:
            h=int(u==2)
            if pending[h]:
                transfer(clock,u,heappop(pending[h]));devs.remove(u)
        wake=math.inf
        if c.steal>=0:
            for u in devs:
                h=int(u==2)
                q=pending[1-h]
                winner=None
                for it in q:
                    miss,clean=candidate(it,h)
                    t=it[0]+c.seek+c.steal*(miss-clean)/(c.p*(c.fast_p if h else 1))
                    if t>clock+1.e-9:
                        wake=min(wake,t);continue
                    value=(t,it)
                    if winner is None or value<winner:winner=value
                if winner:
                    q.remove(winner[1]);heapify(q)
                    transfer(clock,u,winner[1])
        if arrivals or pending[0] or pending[1]:
            new=min([x for x in avail if x>clock+1.e-9]+[arrivals[0][0] if arrivals else math.inf,wake])
            assert np.isfinite(new) and new>clock
            clock=new
    span=max(ends)
    if verify:
        assert len(set(a['id'] for a in out))==served
        z={a['id']:a for a in out}
        for j,(s,start,x) in enumerate(g):
            for k,e in enumerate(x):
                if start>=stop:break
                a=z[e.id]
                assert abs(a['submit']-start)<2e-8
                if k+1<len(x):start=a['end']+x[k+1].gaps
        if c.steal<0 and stop==math.inf:
            u=account(g,m,c)
            assert u['ID_B']==traffic and abs(u['busy_total']-sum(busy))<1e-6
            assert u['floor']<span+1e-6 and not added
    a,b,z=np.quantile(wait,[.5,.9,.99])
    return dict(n=served,output=outputs,prefill=work,ideal=orig,extra=added,read_GB=read_B/GB,
                remote_jobs=far,changes=route,ID_B=traffic,last_start=latest,finish=span,
                tps=outputs/span,tt50=a,tt90=b,tt99=z,d90=np.quantile(slow,.9),
                near_s=busy[0]+busy[1],far_s=busy[2],decode_time=dcount),out


def direct(g,m,c,cap=math.inf):
    """Independent queue event implementation for static session ownership.
    Selection order known from completed predecessors only. No time-driven idle wake-ups."""
    waiting=[[],[]]
    for j,(s,t,_) in enumerate(g):
        if t<cap:heappush(waiting[int(j in m)],(t,j,0))
    durations=[];ends=[]
    for h in (0,1):
        workers=[0.] if h else [0.,0.]
        while waiting[h]:
            at,j,k=heappop(waiting[h]);a=g[j][2][k]
            next_t=max(at,heappop(workers))
            w=a.grid if c.rule=='grid' else a.exact
            size=(a.W+1+a.outputs)*4 if h else 0
            fixed=c.fixed+h*c.rtt+size*8/(GB*c.net)
            r=(a.W-w)*COLD+(STATE if a.W>w else 0)
            start=next_t+fixed+w/(c.p*(c.fast_p if h else 1))+(r/(GB*c.r) if c.r else 0)
            tok=c.d*(c.slow_d if h else 1)*.001
            end=start+a.outputs*tok
            heappush(workers,end)
            durations.append(start+tok-at-h*(a.outputs-1)*4*8/(GB*c.net));ends.append(end)
            if k+1<len(g[j][2]):
                future=end+g[j][2][k+1].gaps
                if future<cap:heappush(waiting[h],(future,j,k+1))
    return max(ends),np.quantile(durations,.9),len(ends)
def sweep(name,g,T,tt,B,config,label,count,cap,detail):
    rows=[]
    N=len(g);c=config
    for seed in range(count):
        m=assign(seed,N,c.K)
        z,records=run(g,m,c,seed==SEED,seed in (0,SEED),stop=cap)
        if seed==SEED:
            detail.extend(dict(cohort=name,case=label,**k) for k in records)
        if c.steal<0 and seed in (0,2,13,SEED):
            finish,tail,n=direct(g,m,c,cap)
            assert abs(z['finish']-finish)<1e-5 and abs(z['tt90']-tail)<1e-5 and n==z['n']
        if T is not None:
            z.update(beat=int(z['finish']<=T),tt_good=int(z['tt90']<=tt),joint=int(z['finish']<=T and z['tt90']<=tt),
                     extra_fixed=(T*3-z['near_s']-z['far_s'])/z['n']+c.fixed,
                     traffic_ratio=z['ID_B']/B)
            if z['remote_jobs']>0 and z['remote_jobs']<z['n']:
                z.update(extra_site=min((T*2-z['near_s'])/(z['n']-z['remote_jobs']),
                                        (T-z['far_s'])/z['remote_jobs'])+c.fixed)
        rows.append(dict(seed=seed,**z))
    z=pd.DataFrame(rows)
    result=dict(cohort=name,case=label,count=count,deadline=T,tt_actual=tt,actual_B=B,
                observed_tps=(z.output.iloc[0]/T if T else None),cut=cap,**c.__dict__)
    for k in z.columns[1:]:
        if k in ['beat','tt_good','joint']:result[k]=z[k].mean();continue
        for tag,v in zip(('10','50','90'),np.quantile(z[k],[.1,.5,.9])):
            result[k+'_'+tag]=v
    samples=[dict(cohort=name,case=label,**r) for r in rows if r['seed'] in [0,1,2,SEED] or (name=='pilot_A' and label in ['base','flex','slow','fast','costly','heavy_far','guard'])]
    return result,samples
def scenarios():
    q=Site()
    return {
        'base':q,'flex':q.change(steal=1),'steal_now':q.change(steal=0),
        'guard':q.change(steal=1,seek=5),
        'tight':q.change(d=20),'slow':q.change(d=25),'slow_flex':q.change(d=25,steal=1),
        'slower':q.change(d=27.5),'slower_flex':q.change(d=27.5,steal=1),
        'slowest':q.change(d=30),
        'fast':q.change(p=12000,fixed=.1),'costly':q.change(p=5000,fixed=.5),
        'cold':q.change(p=8000,r=10,fixed=.25),'cold_slow':q.change(p=5000,r=5,fixed=.5,d=25),
        'long':q.change(fixed=1),'long_flex':q.change(fixed=1,steal=1),
        'no_remote':q.change(K=0),'exact':q.change(rule='exact'),
        'wide':q.change(net=5),'rtt100':q.change(rtt=.1),'one_more':q.change(K=12),
        'one_less':q.change(K=10),'heavy_far':q.change(fast_p=2,slow_d=2),
        'heavy_flex':q.change(fast_p=2,slow_d=2,steal=1),
        'heavy_resize':q.change(fast_p=2,slow_d=2,K=7),
        'heavy_resize_flex':q.change(fast_p=2,slow_d=2,K=7,steal=1),
        'very_heavy_resize':q.change(fast_p=4,slow_d=4,K=4),
        'very_heavy_flex':q.change(fast_p=4,slow_d=4,K=4,steal=1)}
def main():
    folder=Path(sys.argv[1])
    work=datasets(folder)
    c=scenarios()
    results=[];samples=[];detail=[]
    # 256 random warm-up placements. No search over the random seed.
    maincases=['base','flex','slow','slow_flex','cold_slow','heavy_resize','heavy_resize_flex','costly','no_remote','exact','guard']
    for name in COHORT+['window']:
        g,T,tt,B=work[name if name!='window' else 'plan']
        for label in (list(c) if name=='pilot_A' else maincases):
            one,sub=sweep(name,g,T,tt,B,c[label],label,256,300 if name=='window' else math.inf,detail)
            results.append(one);samples.extend(sub)
            print(name,label,*(round(one[k],3) for k in ['finish_50','tps_50','tt90_50','extra_50']),round(one.get('joint',0),3),flush=True)
        write(results,folder,'site_cases');write(samples,folder,'site_samples');write(detail,folder,'site_paths')
    print('validated',len(results))
if __name__=='__main__':main()