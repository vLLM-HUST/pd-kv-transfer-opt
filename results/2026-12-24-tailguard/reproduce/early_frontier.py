"""Separate necessary from newly knowable bytes and re-optimize under original receive deadlines."""
from pathlib import Path
from dataclasses import replace
import sys,itertools
import numpy as np,pandas as pd
from wire_ceiling import maximize,grouped,earliest
from early_pull import records
def split(items,jobs,policy):
    out=[]
    z={a.id:a for a in jobs}
    for x in items:
        y=z[x.id]
        r=tuple(v.queued_ns for v in y.rank)
        b=y.size[policy]//2
        out.append(replace(x,rel=r+x.rel,size=(b,b)+tuple(k-b for k in x.size)))
    return out
def main(folder):
    traces={(s,a):g for s,a,g in grouped(folder)}
    agg=[];events=[];segments=[]
    for s,a,jobs in records(folder):
        for policy in ['pull','state','tail','extent','all']:
            g=split(traces[s,a],jobs,policy)
            rate=1 if a=='B' else 5
            v=dict(series=s,arm=a,policy=policy)
            summary=v|dict(n=len(g),total=sum(sum(x.size) for x in g),early=sum(sum(x.size[:2]) for x in g),
                            lost=sum(len(x.targets) for x in g))
            for hold,name in [(True,'hold'),(False,'share')]:
                p,ts,I,k=maximize(g,rate,hold,True)
                assert p is not None
                summary['solo']=I;summary[name]=p.sum()
                if policy!='tail':continue
                for r in ts:segments.append(dict(**v,mode=name,**r))
                for x,n in zip(g,p):
                    d=int(x.targets[-n]) if n else x.actual if hold else -1
                    e=earliest(x,rate)
                    events.append(dict(**v,mode=name,id=x.id,drops=len(x.targets),earliest=e,
                        first_credit=d,credit=n,single=len(x.targets)-np.searchsorted(x.targets,e)))
            agg.append(summary)
        print(pd.DataFrame(agg[-5:]).to_string(index=False),flush=True)
    for n,z in [('summary',agg),('events',events),('segments',segments)]:
        pd.DataFrame(z).to_csv(folder/('front_'+n+'.csv'),index=False)
if __name__=='__main__':main(Path(sys.argv[1]))
