"""Count cancelable prefix tails under observed per-request clocks.
A one-decision perturbation about a fully current all-sync baseline. No model for
another serving system's network and no pooling, throughput, or latency claims.
Run after relay_provider and relay_inputs --weka: python -B relay_late.py SCRATCH OUT
"""
import sys
import pandas as pd
import numpy as np
from pathlib import Path
from relay_provider import gateway
from audit import write

def compute(t,tag,unit):
    v=t[(t.next_gap>=0)&t.new.gt(0)&(t.W>t.next1)].copy()
    # In a prefix tree, only the part after both the previous high watermark
    # and the LCP with the next turn can be safely halted for the next turn.
    v['new_latest']=np.minimum(v.new,v.W-v.next1)
    v['new_last']=np.minimum(v.new,v.W-v.later)
    assert (v.new_last<=v.new_latest).all()
    low=(2*v.new>v.W).values
    never=v.new_last.values;possible=v.new_latest.values
    result=[]
    for group in ['any','low','repeat']:
        keep=np.ones(len(v),bool) if group=='any' else low if group=='low' else v.run.ge(2).values
        for start in ['arrival','first','complete']:
            include=keep.copy()
            if start=='first':
                if 'ttft' not in v:continue
                include&=v.ok.values
                ms=v.duration.values+v.next_gap.values-v.ttft.values
            elif start=='arrival':ms=v.duration.values+v.next_gap.values
            else:ms=v.next_gap.values
            assert np.all(ms[include]>=0)
            for denom in [0.125,.5,1,2,5,10,20]:
                for delay in ([0,20,100] if denom==1 else [0]):
                    # 20,480 bytes/position only converts rates into readable units.
                    per_s=denom*1e9/8/20480
                    rem=np.maximum(0,v.new.values-np.ceil((ms+delay)*per_s/1000/unit).astype('int64')*unit)
                    clip=np.where(include,np.minimum(rem,possible),0)
                    drop=np.minimum(clip,never)
                    m=v[clip>0]
                    concentration=pd.Series(drop).groupby(v.session.values).sum().nlargest(10).sum()
                    result.append(dict(sample=tag,group=group,start=start,rate=per_s,illustration=denom,
                        delay=delay,block=unit,N=len(t),source=t.new.sum(),candidate=int(include.sum()),
                        turns=len(m),sessions=m.session.nunique(),cost=(m.out-1).sum(),paid=t.out.sum(),
                        halted=clip.sum(),never=drop.sum(),later=(clip-drop).sum(),
                        precision=drop.sum()/max(1,clip.sum()),share=drop.sum()/t.new.sum(),
                        top10=concentration/max(1,drop.sum()),eligible=never[include].sum(),
                        observed=t.ok.sum() if 'ok' in v else 0))
    return result

def main():
    scratch,out=map(Path,sys.argv[1:3])
    t=gateway(scratch)
    r=compute(t,'free',16)
    q=pd.read_parquet(scratch/'relay'/'weka_clock.parquet')
    for who,u in q.groupby('who'):
        t=u.copy()
        low=2*t.new>t.W
        t['run']=low.groupby([t.seg,(~low).cumsum()],sort=False).cumsum()
        r.extend(compute(t,'weka'+who,64))
    write(r,out,'relay_late')
    print(len(r))
if __name__=='__main__':main()
