"""One-pass placement using *observable* lag, without future requests, ending labels or timing.
Initial rule set declared before inspecting outputs. Pooled counters update at current arrival.
Requires free_lru.weeks for FreeInference. Uses the identical decision() on SWE.
"""
from pathlib import Path
import math,sys,random,collections,time
import pandas as pd
import numpy as np
from collections import Counter,defaultdict
from audit import write
from placement import load,run_session,Conf,tri
from frontier import build,verify
F=3144
# floor = percentage of short-threshold benefit retained *at every prefix* of pooled arrivals.
# cost constraints: D inputs and optionally sum of causal Attention position pairs.
def rules(floors=(95,90)):
    for k in (512,2048):
        yield (k,100,False,'short')
        for floor in floors:
            for bound in (False,True):
                for name in ('blind','gap','gap_low','streak','late'):
                    yield (k,floor,bound,name)
class Credit:
    __slots__=('left','area','byte','counter','last','mask')
    def __init__(self):
        self.left=self.area=self.byte=self.counter=self.last=self.mask=0
def decision(c,config,W,d,gap,turn,consecutive):
    """No clock, output or future information. Reference can always be afforded.
    'blind' uses only current d. 'gap' and 'gap_low' use work at P minus work at D.
    'streak' respects the previous D assignment but never compares the two block sets.
    'late' sacrifices some mid-range work early, then allows a larger max after 20 arrivals.
    """
    k,floor,bound,name=config
    if not d:return True
    if name=='short':return d<=k
    assert gap>=0 and d>0
    a=d*(2*W-d+1)//2
    g=d+F
    if d<=k:
        c.left+=d;c.area+=a;c.byte-=floor*g
    # Delaying a significant eligible task may free compute for a subsequent medium one.
    if name=='gap' or name=='gap_low':
        factor=4 if name=='gap_low' else 1
        skip=4*d>3*k and gap*4<factor*k
        buy=d<=k+gap//factor
    elif name=='streak':
        skip=4*d>3*k and not consecutive
        buy=consecutive>=2
    elif name=='blind':
        skip=4*d>3*k
        buy=True
    elif name=='late':
        skip=4*d>3*k and turn<=20
        buy=turn>20
    else:raise ValueError(name)
    accept=(not skip or c.byte<0) if d<=k else (d<=4*k and buy)
    if accept and c.left>=d and (not bound or c.area>=a):
        c.left-=d;c.area-=a;c.byte+=100*g
        assert c.left>=0 and c.byte>=0 and (not bound or c.area>=0)
        return True
    assert c.left>=0 and c.byte>=0 and (not bound or c.area>=0)
    return False

def select_swe(groups,config,order,shared=True,exact=False):
    first=defaultdict(lambda:[0]);streak=defaultdict(int);budget=defaultdict(Credit)
    actions={};ix={}
    for s,idx in order:
        t=groups[s][idx];W=t.row.W
        Q=first[s]
        if exact:
            _,rp=t.hit(Q,Conf())
            d=t.row.exact
        else:
            d=t.row.ideal;rp=max(t.cuts[j] for j in Q)
        debt=W-rp-d
        take=decision(budget[t.row.decode if shared else s],config,W,d,debt,idx+1,streak[s])
        actions[t.row.id]=take
        if not take:Q.append(idx+1);streak[s]=0
        else:streak[s]+=1
    seq,edges=build(groups)
    y=[actions[t.row.id] for t in seq]
    def collect(label,vals):
        roll=[]
        for s,g in groups.items():
            r=run_session(g,Conf(),force=['D' if actions[t.row.id] else 'PD' for t in g])
            roll.extend(r)
        if exact:
            assert all(v['wd']==t.row.exact for t,v in zip(seq,roll))
            w=[t.row.exact for t in seq];f=[(v['wd']>0)*0 for v in roll]
            # Forward bytes saved for a selected input are based on ATT coverage.
            f=[(t.row.W-max(t.cuts)+F) if t.row.exact else 0 for t in seq]
            lag=[u['p_lag'] for u in roll];duty=sum(w)
            gain=duty-sum(u['p'] for u in roll)
            assert gain==sum(u['d'] for u in roll)-sum(lag)
        else:
            gain,_,lag=verify(seq,edges,y)
            w=[t.row.ideal for t in seq];f=[v+F if v else 0 for v in w];duty=sum(w)
        local=[j for j,take in enumerate(y) if take]
        return dict(n=len(seq),selected=len(local),work=duty,forward_units=sum(f),used=sum(w[j] for j in local),
                    saved=sum(f[j] for j in local),d_area=sum(tri(seq[j].row.W,w[j]) for j in local),
                    p_relief=gain,repeat=sum(lag),events=sum(l>0 for l in lag),gt8192=sum(l>8192 for l in lag),
                    gt8192_extra=sum(l for l in lag if l>8192),worst=max(lag),peak_d=max(w[j] for j in local),
                    exact_P=sum(r['p'] for r in roll),exact_D=sum(r['d'] for r in roll),exact_Fwd=sum(r['fwd'] for r in roll),
                    exact_P_read=sum(r['p_input_load'] for r in roll),exact_D_area=sum(r['d_area'] for r in roll))
    return collect('all',y)

def ratios(tab):
    df=pd.DataFrame(tab)
    dims=[k for k in ['dataset','scope','view','sample','k','layout'] if k in df.columns]
    metrics=['selected','used','saved','d_area','p_relief','work','repeat','events','gt8192_extra']
    med=df[df.policy=='short'][dims+metrics].rename(columns={key:'ref_'+key for key in metrics})
    df=df.merge(med,on=dims,validate='m:1',how='left')
    df['retained']=df.saved/df.ref_saved
    df['used_rate']=df.used/df.ref_used
    df['area_rate']=df.d_area/df.ref_d_area
    df['saved_more']=df.p_relief-df.ref_p_relief
    df['p_gain_vs_work']=df.saved_more/df.work
    df['p_relief_share']=df.p_relief/df.work
    df['repeat_fraction']=df.repeat/df.used
    df['saved_rounds']=df.selected/df.ref_selected
    assert (df.work==df.ref_work).all()
    return df
def swe(out):
    g=load(out);events=pd.read_csv(out/'joined.csv')
    raw=[]
    for group in ['plan','no_end17','seen','pilotA','pilotB','diagA','diagB']:
        stamps=None
        if group[-1] in 'AB':
            s=events[(events.series==group[:-1])&(events.arm==group[-1])]
            stamps=dict(zip(s.id,s.start_s));keep=lambda t:t.row.id in stamps
        elif group=='plan':keep=lambda t:True
        elif group=='no_end17':keep=lambda t:not t.row.end17
        else:keep=lambda t:t.row.seen
        sub={s:[t for t in q if keep(t)] for s,q in g.items()}
        assert all(g[s][:len(q)]==q for s,q in sub.items())
        order=[(s,i) for s,q in sub.items() for i in range(len(q))]
        order.sort(key=lambda t:(stamps[sub[t[0]][t[1]].row.id] if stamps else t[1],t[0]))
        for share in ([True,False] if group in ('plan','seen') else [True]):
            for exact in ([False,True] if group in ('plan','seen','no_end17') else [True]):
                for config in rules():
                    k,goal,bound,name=config
                    q=select_swe(sub,config,order,share,exact)
                    raw.append(dict(dataset='swe',sample=group,layout='per_D' if share else 'per_session',
                                    view='exact' if exact else 'ideal',k=k,floor=goal,area=bound,policy=name,**q))
    table=ratios(raw)
    assert (table.used_rate<=1).all()
    assert (table.loc[table.area,'area_rate']<=1).all()
    assert (table.query('view=="ideal"').eval('100*retained+1e-8>=floor')).all()
    # The exact view spends a conservative forecast using restorable positions, no private future.
    write(table,out,'online_swe')
    show(table.query('layout=="per_D" and sample=="plan" and view=="ideal" and floor>=95'))

def show(q):
    print(q[['k','floor','area','policy','selected','used_rate','area_rate','retained','p_relief','saved_more','p_gain_vs_work','gt8192_extra']].round(5).to_string(index=False),flush=True)

if __name__=='__main__':swe(Path(sys.argv[1]))