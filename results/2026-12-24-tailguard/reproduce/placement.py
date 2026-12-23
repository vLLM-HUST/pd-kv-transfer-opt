"""Causal resource accounting for two independent stores. No clock or latency claims.

All paths consume the same prompt and output, with h(N-1) as their common position
convention. No foresight in online actions. Oracle labels, when used, are explicit.
Read python -B placement.py OUT where OUT contains plan.csv and history_lcp.jsonl.gz.
"""
import sys, math, json, gzip
from pathlib import Path
from collections import Counter, namedtuple
from dataclasses import dataclass
from functools import lru_cache
import numpy as np
import pandas as pd
from audit import write, rows, STATE, PAGE, ATT
BYTE=2*ATT//PAGE
assert STATE==3144*BYTE
F=STATE//BYTE

def tri(T,n):
    return n*(2*T-n+1)//2

@dataclass(frozen=True)
class Conf:
    # These are policies, not the systems that inspired them.
    route:str='short'        # selected path
    limit:int=512
    restore:str='exact'      # exact endpoints, grid (2048), recent, minimal, nativeD
    transfer:str='slice'     # page, tail, slice, anchor
    sync:str='none'          # P repair when D handled prior local prefills
    quota:int=0              # used only for causal periodic/price rules
    finish:str='off'         # off, user, cold, all, extreme, anylong
    cap:int=0                # 0 means no length cap for source decode
    maxD:int=0               # optional active-length guard
    slots:int=0              # optional number of past generations per site
    hw:int=0                 # history beyond warmup available under ideal storage
    def key(self):
        return '-'.join(map(str,self.__dict__.values()))
    def change(self,**opts):
        return Conf(**(self.__dict__|opts))

@dataclass
class Turn:
    row:object
    k:int
    previous:tuple
    exact:tuple
    cuts:tuple
    grid:tuple
    base:int
    site_extra:int
    hist_att:int
    def hit(self,pool,conf,intermediates=()):
        """Return (attention coverage, restorable boundary).
        A transferred endpoint does not itself supply earlier aligned GDN checkpoints.
        'exact', 'recent', 'grid' are deliberately generous about intermediate availability.
        'minimal' requires only final states at observed past inputs.
        'nativeD' grants aligned states exclusively for locally computed full pages.
        """
        if conf.slots:
            pool=pool[-conf.slots:]
        floor=self.site_extra if conf.hw else 0
        # The optional exogenous floor is only for a previously seen, older winning
        # branch (not a free copy of intervening D-local suffixes).
        A=max((self.cuts[j] for j in pool),default=0)
        A=max(A,self.hist_att if conf.hw else 0)
        R=0
        if conf.restore!='grid':
            cand=pool[-1:] if conf.restore=='recent' else pool
            R=max((self.exact[j] for j in cand),default=0)
        if conf.restore in ('exact','recent','grid'):
            R=max(R,A//PAGE*PAGE)
        elif conf.restore=='nativeD':
            # Entries are (prior index, first exclusive recoverable position).
            for j,start in intermediates:
                if self.grid[j]>start and (not conf.slots or j in pool):
                    R=max(R,self.grid[j])
        else:assert conf.restore=='minimal'
        if conf.hw:
            R=max(R,floor if conf.restore!='grid' else floor//PAGE*PAGE)
        assert 0<=R<=A<=self.row.W
        return A,R

def load(out):
    x=pd.read_csv(out/'plan.csv')
    hist={f"{q['session']}-{q['turn']}":q['lcp'] for q in rows(out/'history_lcp.jsonl.gz')}
    past=pd.read_csv(out/'before_warm.csv').set_index('id').to_dict(orient='index')
    # Do not expose future outputs, completion, or later prompt metadata to choose().
    sessions={}
    for s,g in x.groupby('session'):
        seed=int(g.prev.iloc[0])
        prev=[seed]
        turns=[]
        for k,row in enumerate(g.itertuples(),1):
            limits=hist[row.id]
            assert len(limits)==k
            match=tuple(min(T,row.W,L) for T,L in zip(prev,limits))
            exact=tuple(T if T<=q else 0 for T,q in zip(prev,match))
            aligned=tuple(q//PAGE*PAGE for q in match)
            site=int(past[row.id]['pre_R'])
            prior=int(past[row.id]['pre_A'])
            r=Turn(row,k,tuple(prev),exact,match,aligned,seed,site,prior)
            assert row.W-max(aligned)==row.base
            assert row.W-max(max(aligned),max(exact))==row.exact
            assert row.W-max(max(aligned),max(exact),site)==row.exact_history
            assert prior<=row.W
            turns.append(r)
            prev.append(row.W)
        assert [b.row.seen for b in turns]==sorted([e.row.seen for e in turns],reverse=True)
        sessions[s]=turns
    return sessions

# W, wP, wD, P-hit, D-hit and last_role are known at admission.
# Output length, future turns and losses are intentionally absent.
Decision=namedtuple('Decision','W p d pA dA fwd last_role rank index')

def transfer(T,A,R,style,allow_noop=True):
    """Logical payload only. Control, token IDs, header and RTT are separate."""
    assert R<=A and A<=T
    if allow_noop and R==T:return 0
    if style=='page':return STATE+2*ATT*((T+PAGE-1)//PAGE-A//PAGE)
    if style=='tail':return STATE+BYTE*(T-A//PAGE*PAGE)
    if style=='slice':return STATE+BYTE*(T-A)
    if style=='anchor':return STATE+BYTE*(T-R)
    raise ValueError(style)

def choose(c,u):
    a=c.route
    if a=='p':local=False
    elif a=='d':local=True
    elif a=='short':local=u.d<=c.limit
    elif a=='dynamo':local=u.d+1<c.limit and (u.d+1)/(u.W+1)<.7
    elif a=='ratio':local=(u.d+1)/(u.W+1)<c.limit/1000
    elif a=='shape':local=u.d*(1+u.W/65536)<=c.limit
    elif a=='heavy':local=u.d>=c.limit
    elif a=='pay':
        # c.quota is p-prefill token-equivalents per second at a 1 Gbps link.
        # D compute price normalized to P via limit / 100. Joint load-free comparison.
        local=u.d*c.limit/100<=u.p+u.fwd*c.quota/125e6
    elif a=='sticky':local=u.rank>=c.limit
    elif a=='round':local=(u.index%2==1)
    else:raise ValueError(a)
    if c.maxD and u.W>c.maxD:local=False
    if local:return 'D'
    if c.finish=='all' or (c.finish=='user' and u.last_role=='user') or (
        c.finish=='cold' and u.d>=8192 and u.last_role=='user') or (
        c.finish=='extreme' and u.d>=32768) or (c.finish=='anylong' and u.d>=8192):
        return 'P'
    return 'PD'

def history_bytes(T,A,R,style,payload):
    """Logical prefix load into HBM, excluding the remote payload and overlap.
    If the endpoint is already usable at the destination, it must also be loaded.
    """
    if payload==0:return BYTE*R+(STATE if R else 0)
    C=A//PAGE*PAGE if style in ('page','tail') else (R if style=='anchor' else A)
    return BYTE*C

def run_session(turns,c,rank=0,force=None):
    P=[0];D=[0];p_grid=[(0,0)]
    # The measured warm-up is P -> D. A received endpoint and its ATT pages
    # do not entitle D to intermediate recurrent checkpoints.
    d_grid=[]
    records=[]
    last_exec='-';dstreak=0
    for j,turn in enumerate(turns):
        row=turn.row
        W=row.W
        ap,rp=turn.hit(P,c,p_grid)
        ad,rd=turn.hit(D,c,d_grid)
        pd=transfer(W,ad,rd,c.transfer,allow_noop=c.transfer!='page')
        wp=W-rp;wd=W-rd
        u=Decision(W,wp,wd,ap,ad,pd,row.last_role,rank,turn.k)
        route=choose(c,u) if force is None else force[j]
        assert route in ('D','PD','P')
        pre=route
        out=row.target_tokens
        pcalc=dcalc=fwd=rev=shadow=replay=po=do=swap=0
        # Decode outputs never feed choose(). With a cap, a response already
        # completed stays at P. Otherwise the full prompt still goes to D.
        if route=='P' and c.cap and out>c.cap:
            po=c.cap
            replay=c.cap
            route='PD'
        elif route=='P':po=out
        do=out-po
        if route=='D':
            dcalc=wd
            D.append(turn.k);d_grid.append((turn.k,rd))
            dstreak+=1
            if c.sync=='shadow' or (c.sync=='periodic' and dstreak>=c.quota) or (c.sync=='level' and wp>=c.quota):
                shadow=wp
                P.append(turn.k);p_grid.append((turn.k,rp));dstreak=0
            elif c.sync=='writeback':
                rev=transfer(W,ap,rp,c.transfer)
                P.append(turn.k);dstreak=0
        else:
            if rd>rp:
                gap=rd-rp
                cost=transfer(rd,min(ap,rd),rp,c.transfer)
                if c.sync=='reverse' or (c.sync=='choose' and cost*c.quota<gap*125000000):
                    swap=gap
                    rev=cost
            pcalc=wp-swap
            P.append(turn.k);p_grid.append((turn.k,rp+swap));dstreak=0
            if route=='PD':
                fwd=pd
                D.append(turn.k)
        first_exec='D' if route=='D' else 'P'
        base_cost=row.base if c.restore=='grid' else row.exact_history if c.hw else row.exact
        gap_to_d=wp-wd
        p_extra=max(0,pcalc-base_cost)
        d_extra=max(0,dcalc-base_cost)
        pstale=max(0,gap_to_d) if route!='D' else 0
        dstale=max(0,-gap_to_d) if route=='D' else 0
        rec=dict(id=row.id,session=row.session,turn=row.turn,seen=row.seen,end=row.end,end17=row.end17,stable=row.stable,
          home=row.decode,W=W,output=out,planned=pre,route=route,wp=wp,wd=wd,rp=rp,rd=rd,ap=ap,ad=ad,
          naive=base_cost,p=pcalc,d=dcalc,po=po,do=do,shadow=shadow,replay=replay,swap=swap,
          shifted=int(route=='D'),onp=int(route=='P'),onpd=int(route=='PD'),rev=rev,fwd=fwd,sync_B=rev+fwd,
          p_add=p_extra,d_add=d_extra,p_lag=pstale,d_lag=dstale,
          changed=int(j>0 and first_exec!=last_exec),to_p=int(first_exec=='P' and last_exec=='D'),
          to_d=int(first_exec=='D' and last_exec=='P'),d_tokens=dcalc+replay,
          p_tokens=pcalc+shadow,cost=pcalc+dcalc+replay+shadow,
          p_area=tri(W,pcalc)+tri(W,shadow),d_area=tri(W,dcalc)+tri(W+replay,replay),
          p_output_area=tri(W+po,po),d_output_area=tri(W+po+do,do),
          p_input_load=(0 if route=='D' and not shadow else
                        history_bytes(rd,min(ap,rd),rp,c.transfer,rev) if swap else BYTE*rp+(STATE if rp else 0)),
          d_input_load=(0 if route=='P' else (BYTE*rd+(STATE if rd else 0)) if route=='D'
                        else history_bytes(W,ad,rd,c.transfer,fwd)),
          # Read traffic here assumes cold HBM at both sites and a byte-readable prefix.
          # It omits loading for writebacks, incoming wire data and generated tokens.
          p_peak_lag=max(0,pcalc-base_cost),d_peak_lag=max(0,dcalc-base_cost))
        assert po+do==out and rec['cost']==rec['p_tokens']+rec['d_tokens']
        assert pcalc+dcalc>=row.ideal or c.hw
        records.append(rec);last_exec=first_exec
    return records


SUM_KEYS='output p d po do shadow replay swap shifted onp onpd rev fwd sync_B p_add d_add p_lag d_lag changed to_p to_d d_tokens p_tokens cost p_area d_area p_output_area d_output_area p_input_load d_input_load naive'.split()

def summarize(q,c,name,group):
    r=dict(name=name,group=group,n=len(q),**c.__dict__)
    r.update({k:int(sum(v[k] for v in q)) for k in SUM_KEYS})
    for role in ['D0','D1']:
        v=[w for w in q if w['home']==role]
        for k in ['d_tokens','d_area','do','fwd','shifted']:
            r[role+'_'+k]=int(sum(x[k] for x in v))
    for z in ['p','d','p_peak_lag','d_peak_lag','p_lag','d_lag','fwd']:
        val=np.fromiter((v[z] for v in q),dtype='int64')
        r['peak_'+z]=int(max(val,default=0))
        if z.endswith('_lag'):
            g=val[val>0]
            r['nz_'+z]=len(g)
            r['p90nz_'+z]=np.quantile(g,.9) if len(g) else None
    r['overshoot']=r['cost']-r['naive']
    return r

def simulate(sessions,c):
    return [w for rank,g in enumerate(sessions.values()) for w in run_session(g,c,rank)]

def grid():
    for mem in ('grid','exact','recent','minimal','nativeD'):
        for tx in ('page','slice'):
            b=Conf(restore=mem,transfer=tx)
            yield 'Pall',b.change(route='p')
            yield 'Dall',b.change(route='d')
            yield 'Ponly',b.change(route='p',finish='all')
            yield 'Dynamo2048',b.change(route='dynamo',limit=2048)
            yield 'Round',b.change(route='round')
            yield 'Ratio5pct',b.change(route='ratio',limit=50)
            yield 'Shape1024',b.change(route='shape',limit=1024)
            for k in [128,256,512,1024,2048,4096,8192,16384,32768]:
                yield 'Short'+str(k),b.change(limit=k)
    for tx in ('anchor','tail'):
        for k in [0,512,2048]:
            yield ('Short'+str(k) if k else 'Pall'),Conf(transfer=tx,limit=k,route='short' if k else 'p')
    for tx in ['page','slice']:
        for k in [256,512,1024,2048,4096,8192]:
            b=Conf(limit=k,transfer=tx)
            for sync,values in [('shadow',[0]),('reverse',[0]),('writeback',[0]),('periodic',[2,4,8]),
                              ('level',[1024,4096,16384]),('choose',[500,1000,2000,4000,8000,16000])]:
                for n in values:
                    yield 'Short'+str(k),b.change(sync=sync,quota=n)
            for r in ['cold','user','extreme','anylong','all']:
                for n in [0,32,128]:
                    yield 'Short'+str(k),b.change(finish=r,cap=n)
    for k in [0,256,512,1024,2048,4096,8192,999999]:
        b=Conf(limit=k,route=('d' if k>200000 else 'short' if k else 'p'))
        for tx in ('page','slice'):
            yield 'History'+str(k),b.change(hw=1,transfer=tx)
            for slots in [1,2,3,8,16]:
                if not k or k==512 or k==2048:yield 'Limit'+str(k),b.change(slots=slots,transfer=tx)
    for k in [100,150,200,300,500,1000]:
        for p in [1000,4000,8000]:
            yield 'price',Conf(route='pay',limit=k,quota=p)
    for k in [512,1024,2048]:
        for cap in [32768,65536,98304]:
            yield 'Cap'+str(k),Conf(limit=k,maxD=cap)

def tests(g):
    # A synthetic monotone chain, no branch edits. The D-only prefix
    # cannot update the source when no reverse transfer took place.
    tr=[]
    from types import SimpleNamespace
    prev=[2000]
    for i,W in enumerate([2100,2450,4000,4350,4470]):
        u=SimpleNamespace(W=W,session='test',id=str(i),turn=i,seen=True,end=False,end17=False,stable=True,
                        decode='D0',prev=prev[-1],exact=W-prev[-1],last_role='tool',target_tokens=13,
                        base=W-prev[-1]//PAGE*PAGE,ideal=W-prev[-1])
        tr.append(Turn(u,i+1,tuple(prev),tuple(prev),tuple(prev),tuple(z//PAGE*PAGE for z in prev),2000,0,0))
        prev.append(W)
    q=run_session(tr,Conf())
    assert [i['route'] for i in q]==['D','D','PD','D','D']
    assert q[2]['p']==2000 and q[2]['d']==0 and q[2]['p_lag']==450
    q=run_session(tr,Conf(sync='reverse'))
    assert q[2]['p']==1550 and q[2]['rev']==STATE+450*BYTE
    q=run_session(tr,Conf(finish='all'))
    assert q[2]['po']==13 and q[3]['d']==0 and q[3]['wd']==1900
    assert transfer(2048,2048,2048,'slice')==0 and transfer(2048,2048,2048,'page',False)==STATE
    for name in ['p','d','short']:
        q=simulate(g,Conf(route=name,transfer='page'))
        if name=='p':assert sum(i['fwd'] for i in q)==sum(r.row.wire for t in g.values() for r in t)
        if name=='d':assert sum(i['p']+i['fwd'] for i in q)==0
        assert all(i['wd']==i['naive'] for i in q)
        if name!='short':assert all(i['cost']==i['naive'] for i in q)

def main():
    out=Path(sys.argv[1])
    sessions=load(out);tests(sessions)
    summary=[];details=[]
    for i,(name,conf) in enumerate(grid()):
        records=simulate(sessions,conf)
        if conf.restore=='exact' and conf.transfer=='slice' and conf.sync=='none' and conf.hw==0 and not conf.maxD and not conf.slots and (
            name in ('Short512','Short2048') and ((conf.finish=='off') or (conf.finish in ('anylong','cold','user') and conf.cap==32))):
            details.extend([dict(name=name,finish=conf.finish,cap=conf.cap,**u) for u in records])
        masks=[('plan',records),('seen',[r for r in records if r['seen']]),
               ('no_end17',[r for r in records if not r['end17']])]
        for group,q in masks:summary.append(summarize(q,conf,name,group))
    write(summary,out,'policies')
    write(details,out,'paths')
    R=pd.DataFrame(summary)
    print('cases',len(R)//3,'policies',R[['name']+list(conf.__dict__.keys())].drop_duplicates().shape[0])
    print(R[(R.group=='plan')&(R.restore=='exact')&(R.transfer=='slice')&(R.finish=='off')&
            (R.sync=='none')&(R.hw==0)&(R.slots==0)&(R.maxD==0)&(R.route!='pay')][
            ['name','shifted','p','d','cost','fwd','to_p','p_lag','nz_p_lag','peak_p_lag','p_input_load','d_input_load']].to_string(index=False))

if __name__=='__main__':main()
