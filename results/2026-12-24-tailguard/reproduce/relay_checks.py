"""Second implementation with a direct radix-trie oracle on SWE and random chains;
validate origin vs replica scores, cap, first-availability accounting and convex mixtures.
python -B relay_checks.py OUT
"""
from pathlib import Path
import math,sys,random,itertools
import pandas as pd
import numpy as np
from audit import STATE,ATT,PAGE,write
from relay_return import inputs,records
from relay_inputs import paths,overlap
def summary(v):
    keys=list(v.columns[:14]);keys.remove('week');keys.append('shield')
    q=v.groupby(keys,as_index=False).agg({k:('max' if k.startswith('max') else 'sum') for k in v.columns[14:] if k not in keys})
    q['save']=100*(q.raw-q.wire)/q.raw
    q['src_pct']=q.src/q.output*100
    q['extra']=q.src-q.src0
    q['extra_pct']=100*q.extra/q.output
    q['extra_steps']=q.delay/q.rate
    q['longest_steps']=q.maxwait/q.rate
    q['max_debt']=q.maxrepay/q.rate
    q['return_pct']=100*q.repay/q.gross.replace(0,np.nan)
    q["attention_extra"]=q.context+q.decode_self-q.context0-q.decode_self0
    return q
def direct(data,p):
    # Rebuild using all past pairwise LCPs and a sent extent per turn,
    # independent of the C++ compressed tree and its store implementation.
    k=p.kind;Q=p.unit;F=p.F;speed=p.rate;score=p.H;cap=p.cap if p.cap>=0 else 10**12
    W=Z=base=wire=src=cancels=late=repays=0
    for g in data.values():
        extent=[g[0].base]
        streak=0
        for t in g:
            w=t.row.W;m=math.ceil(w/Q)*Q+F
            src_h=max(t.cuts)//Q*Q
            h=max(min(z,e) for z,e in zip(t.cuts,extent))//Q*Q
            low=src_h*100<w*score
            streak=(streak+1) if low else 0
            use=h*100<w*score if k!='P' else low
            rescue=bool(p.shield and h<src_h and not low)
            use=use or rescue
            delta=m-src_h if p.shield==2 and rescue else 0
            pay=0
            length=t.row.target_tokens-1
            if use:
                # A tick can complete exactly when main becomes ready.
                for i in range(1,min(cap,length)+1):
                    if delta+i*speed>m-h:break
                    pay+=1
            src+=pay
            can=(k in ('P','all') or k=='reset' and low or k=='repeat' and streak>=p.arg)
            sent=m-h
            if use and can and pay==length:
                sent=min(sent,math.ceil((delta+(pay+p.hand)*speed)/p.chunk)*p.chunk)
            covered=w
            if sent<m-h:
                cancels+=1
                covered=h if p.drop else min(w,h+max(0,sent-F*p.front)//Q*Q)
            extent.append(covered)
            base+=m-src_h
            wire+=sent;repays+=src_h-h
            W+=1;Z+=length+1
    return (W,Z,base,wire,src,cancels,repays)

def check(out,table):
    count=0
    for lab,data,obs in inputs(out):
        g=table[(table['sample']==lab)&table.kind.isin(['P','all','sync','reset','repeat'])]
        for p in g.itertuples():
            z=direct(data,p)
            assert z==(p.n,p.output,p.raw,p.wire,p.src,p.cancel,p.repay),(p,z)
            count+=1
    print('independently validated',count)
    return count
def convex(q,extra,col="extra"):
    pts=[(0.,0.,'sync')]+[(float(getattr(r,col)),float(r.save),r.kind+str(r.arg)) for r in q.itertuples()]
    best=(0.,'sync','sync',1.,0.)
    for (x,y,n),(u,v,m) in itertools.product(pts,repeat=2):
        if x>extra:continue
        if u>extra:
            a=(u-extra)/(u-x)
            best=max(best,(a*y+(1-a)*v,n,m,a,float(extra)))
        else:best=max(best,(y,n,n,1.,x))
    return best
def main():
    out=Path(sys.argv[1])
    v=pd.read_csv(out/'relay_progress.csv')
    g=summary(v)
    checked=check(out,g)
    # Any mixing of two static rule choices on independent segments is
    # allowed. This is a retrospective expected budget, not an online guarantee.
    def chosen(q):
        return q.query("group==0 and F==0 and unit==1 and cap==-1 and hand==0 and front==0 and drop==0 and H==50 and rate==128 and shield==2")
    def envelope(q,label):
        q=chosen(q)
        base=q[~q.kind.eq('repeat')]
        res=[]
        for r in q[q.kind=='repeat'].itertuples():
            for comparison in ['static','history']:
                candidate=base if comparison=='history' else base[base.kind.isin(['all','reset','bytes','hit','weighted','limit','previous'])]
                for field in ['extra','attention_extra','rescue_context']:
                    bound,n,m,alpha,used=convex(candidate,getattr(r,field),field)
                    res.append(dict(sample=r.sample,period=label,k=r.arg,extra=r.extra,ratio=r.extra_pct,
                        comparison=comparison,budget=field,save_pct=r.save,compared_choices=len(candidate)+1,convex_pct=bound,a=n,b=m,probability=alpha,
                        effective_budget=used,delta=r.save-bound))
        return res
    report=[]
    for lab,q in g.groupby('sample'):report.extend(envelope(q,'all'))
    for tag,q in [('early',v[v.week.between(1,12)]),('late',v[v.week>12])]:
        report.extend(envelope(summary(q),tag))
    main=g[(g.kind.isin(['sync','P','all','reset','repeat','limit'])) &
           (~g.kind.eq('limit')|g.arg.eq(g.rate*40))]
    write(main,out,'relay_core')
    write(report,out,'relay_envelope')
    write(chosen(g),out,'relay_control')
    print(pd.DataFrame(report).query("sample=='free' and k in [2,3] and comparison=='history' and budget=='extra'").round(4).to_string(index=False))
if __name__=='__main__':main()
