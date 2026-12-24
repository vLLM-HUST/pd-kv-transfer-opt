"""Replay actual checkpoint origins, not just the possible match lengths.
Each session has two persistent histories, each with only one endpoint and k grid checkpoints.
python -B eight_hold_check.py OUT
"""
from audit import write,PAGE,ATT,STATE
import numpy as np,pandas as pd,sys
from pathlib import Path
from eight_history import packed
def audit(g,k):
    end=[0,0];grids=[{},{}];log=[]
    for r in g.itertuples():
        p=int(r.side);o=end[p];w=int(r.W);l=int(r.att_hit)
        assert r.sent_head==o and l<=min(o,w)
        # May use only a compatible checkpoint actually created by this head.
        usable=[0]+([o] if o==l else [])+[b for b in grids[p] if b<=l]
        start=max(usable)
        assert start==(r.endpoint,r.anchor1,r.anchor2)[k]
        assert w>=start
        wanted=[j for j in range((w//PAGE)*PAGE,(w//PAGE-k)*PAGE,-PAGE) if j>0]
        new={};built=inherited=0
        for j in wanted:
            if j>start:
                new[j]=r.turn;built+=1
            elif j==o and j<=l:
                new[j]=grids[p].get(j,r.prev);inherited+=1
            else:
                assert j<=l and j in grids[p]
                new[j]=grids[p][j];inherited+=1
        if start==w:assert (start in grids[p] or start==o)
        end[p]=w;grids[p]=new
        log.append(dict(session=r.session,turn=r.turn,id=r.id,side=p,W=w,head=o,lcp=l,start=start,k=k,
            grid1_turn=new.get(wanted[0],-1) if k and wanted else -1,
            grid2_turn=new.get(wanted[1],-1) if len(wanted)>1 else -1,
            inherited=inherited,built=built,work=w-start,network_B=packed(w,start,128)))
    return log
def main():
    out=Path(sys.argv[1])
    a=pd.read_csv(out/'eight_steps.csv').query("cohort=='full'")
    s=pd.read_csv(out/'eight_network.csv').query("align==128").set_index('view')
    r=[]
    for k in (0,1,2):
        x=pd.DataFrame([v for _,q in a.groupby('session') for v in audit(q,k)])
        assert len(x)==3243 and x.network_B.sum()==s.loc[('endpoint','anchor1','anchor2')[k],'bytes']
        print(k,x.work.sum(),x.inherited.sum(),x.built.sum(),x.network_B.sum())
        r.append(x)
    write(pd.concat(r),out,'eight_provenance')
if __name__=='__main__':main()