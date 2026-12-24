"""Audit the two-site *oracle*. No queueing or throughput simulated.
python -B cut_stats.py SCRATCH OUT after cut_hull.cpp
"""
from pathlib import Path
import numpy as np,pandas as pd,sys,math
from audit import write,STATE,ATT,PAGE
BYTE=2*ATT//PAGE;FIX=STATE//BYTE
TAGS=['pilotA','pilotB','diagA','diagB','plan','trim','valid','validTrim','validClean','wekamain','wekasub','free']
MODES=['tree','transfer','duplicate1','duplicate4','area','segment','per_turn']
BUDGET=[0,.01,.02,.03,.05,.062,.075,.10,.125,.15,.175,.2,.25,.30,.40,.50,.60,.75,.9,1.]
TARGET=[.2,.3,.4,.5,.6,.7,.8,.9,1.]
def load(tmp,tag):
    a=np.fromfile(tmp/'relay'/(tag+'.hull'),dtype='<i8').reshape(-1,6)
    return pd.DataFrame(a,columns=['wk','cat','mode','c','g','i'])

def groups(tag,x):
    yield 'all',x
    if tag in ('free','wekamain','wekasub'):
        for label,valid in [('complete',(x.cat//2)%2==1),('extension',x.cat%2==1),('other',x.cat%2==0),
                ('no_eval_cap256' if tag=='free' else 'long',x.cat>=4)]:
            if valid.sum():yield label,x[valid]
    if tag=='free':
        yield 'first12',x[x.wk<=12]
        yield 'last4',x[x.wk>12]
        yield 'first12_noeval',x[(x.wk<=12)&(x.cat>=4)]
        yield 'last4_noeval',x[(x.wk>12)&(x.cat>=4)]
        for week,y in x.groupby('wk'):yield 'wk%02d'%week,y

def hull(q):
    c=q.c.to_numpy();g=q.g.to_numpy()
    idx=np.argsort(-g/c,kind='stable')
    assert (c>0).all() and (g>=0).all()
    # Double ordering is exact except for possible ties. Verify each adjacent slope using integers.
    for i,j in zip(idx[:-1],idx[1:]):
        if int(g[i])*int(c[j])<int(g[j])*int(c[i]):raise AssertionError((i,j))
    return np.r_[0,np.cumsum(c[idx])],np.r_[0,np.cumsum(g[idx])]
def data(x,y,r):
    a=int(round(r*1_000_000))
    # Integer floor on total permitted output, with fractional interpolation for the upper bound.
    cap=int(x[-1])*a//1_000_000
    i=np.searchsorted(x,cap,side='right')-1
    j=min(i+1,len(x)-1)
    u=0 if x[i]==x[j] else (cap-x[i])/(x[j]-x[i])
    b=y[i]+u*(y[j]-y[i])
    return dict(cap_out=cap,lo_out=x[i],hi_out=x[j],lo_gain=y[i],hi_gain=y[j],gain=b,
                fraction=b/y[-1],unmoved=y[-1]-b,lo_frac=y[i]/y[-1],hi_frac=y[j]/y[-1])
def inverse(x,y,r):
    amount=r*y[-1]
    j=np.searchsorted(y,amount)
    if j==0:return 0.
    z=x[j-1]+(amount-y[j-1])*(x[j]-x[j-1])/(y[j]-y[j-1])
    return z/x[-1]
def main():
    scratch,out=map(Path,sys.argv[1:3])
    results=[];cross=[];prices=[];margins=[]
    for tag in TAGS:
        x=load(scratch,tag)
        for group,q in groups(tag,x):
            units=q[q['mode']==6];U=int(units.g.sum());O=int(units.c.sum())
            if not len(units) or not U:continue
            base=dict(tag=tag,group=group,chains=units.i.nunique(),jobs=len(units),output=O,new=U)
            heads={}
            for t,h in q.groupby('mode'):
                c,b=hull(h)
                kind=MODES[t];heads[kind]=(c,b)
                assert c[-1]==O
                if kind!='area':assert b[-1]==U+(FIX*len(units) if t==1 else 0)
                for r in BUDGET:
                    z=data(c,b,r)
                    results.append(dict(**base,mode=kind,total=b[-1],q=r,**z))
                for tr in TARGET:
                    prices.append(dict(**base,mode=kind,target=tr,min_fraction=inverse(c,b,tr)))
            for r in BUDGET:
                d={k:data(*v,r) for k,v in heads.items()}
                assert d['segment']['fraction']<=d['tree']['fraction']+1e-10
                assert d['tree']['fraction']<=d['per_turn']['fraction']+1e-10
                assert d['duplicate4']['fraction']<=d['duplicate1']['fraction']+1e-10
                assert d['duplicate1']['fraction']<=d['tree']['fraction']+1e-10
                y=d['transfer']
                rec=dict(**base,q=r,**{k:v['fraction'] for k,v in d.items()},
                    cap_out=y['cap_out'],wire_floor_B=y['unmoved']*BYTE,wire_base_B=(U+FIX*len(units))*BYTE)
                cross.append(rec)
                if r in (.05,.062,.10,.20):
                    for tr in TARGET:
                        a=d['tree'];missing=max(0,U*tr-a['gain'])
                        margins.append(dict(**base,q=r,target=tr,saved_max=a['gain'],missing=missing,
                          need_attention_B=missing*BYTE,lo_achieved=a['lo_gain']/U,cap_out=a['cap_out']))
    write(results,out,'cut_bound')
    write(cross,out,'cut_view')
    write(prices,out,'cut_min_output')
    write(margins,out,'cut_gap')
    print(pd.DataFrame(cross).query("group=='all' and q==.1")[
           'tag jobs output new segment tree per_turn area duplicate4 transfer'.split()].round(4).to_string(index=False),flush=True)
if __name__=='__main__':main()