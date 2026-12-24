"""Read actual full-sequence admission requirements on the diagnostic P, both arms.
python -B site_gate.py SNAPSHOT/tailguard-tcp-pilot-1p2d OUT
"""
from audit import events,rows,write,de_rid,PAGE
from collections import defaultdict,Counter
from pathlib import Path
import sys,pandas as pd
def main(base,out):
    a=[]
    for arm in 'AB':
        p=base/'diagnosis'/arm
        raw=list(rows(p/'client.jsonl.gz'))
        stamp,=[r['window_start'] for r in raw if 'window_start' in r]
        g={r['id']:r for r in raw if r.get('start',0)>=stamp}
        pmap={r['p_id']:i for i,r in g.items() if 'p_id' in r}
        hits=Counter()
        for e in events(p):
            if e['instance']!='P0' or e['event']!='tick' or not e.get('denial') or e['ts_ns']<stamp:continue
            rawid,mode,num,free,water,res=e['denial']
            if mode!='full':continue
            assert water==0 and res==0
            k=pmap.get(de_rid(rawid))
            if k is None:continue
            n=(g[k]['input_tokens']-1+PAGE-1)//PAGE+3
            assert num<=n+3 and n>3
            hits[(k,n,num)]+=1
        for (k,n,u),c in hits.items():
            a.append(dict(series='diag',arm=arm,id=k,base=n,need=u,margin=u-n,times=c,state=g[k]['state']))
    print(pd.DataFrame(a).groupby(['arm','state','margin']).times.agg(['size','sum']))
    write(a,out,'site_gate')
if __name__=='__main__':main(*map(Path,sys.argv[1:3]))