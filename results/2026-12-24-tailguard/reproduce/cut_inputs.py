"""Two additional SWE cohorts. Run after eight_history.py and relay_inputs.py.
Usage: python -B cut_inputs.py SCRATCH OUT
"""
import sys,numpy as np,pandas as pd
from pathlib import Path
from relay_inputs import Out,paths,overlap
from eight_history import build

def main():
    scratch,out=map(Path,sys.argv[1:3])
    root=scratch/'relay'
    seed=pd.read_csv(out/'eight_steps.csv')
    raw=pd.read_csv(out/'views.csv').rename(columns={'original_lcp':'prefix_tokens'})
    raw['prompt_tokens']=raw.actual
    c={s:build(g) for s,g in raw.groupby('session')}
    for tag in ('valid','validTrim','validClean'):
        stream=Out(root/(tag+'.rad'))
        v=seed[seed.cohort=='valid'].copy()
        if tag!='valid':v=v[~v.end17]
        if tag=='validClean':v=v[v.gid>0]
        for _,g in v.groupby((v.i==0).cumsum()):
            if len(g)<2:continue
            assert g.session.nunique()==1
            r=c[g.session.iat[0]]
            w=g.W.to_numpy()
            h=np.minimum(w[:,None],np.minimum(w[None,:],r[np.ix_(g.turn.values,g.turn.values)]))
            near=[(0,0)]+[(int(h[j,:j].argmax()),int(h[j,:j].max())) for j in range(1,len(g))]
            assert np.array_equal(g.oracle_att.to_numpy(),[z for i,z in near])
            p,n=paths(w,near)
            for i,a in enumerate(p):
                for j in range(i):assert overlap(a,p[j])==h[i,j]
            stream.add(w,g.target_tokens.to_numpy(),near,p,True,True,all(h[i-1,i]==w[i-1] for i in range(1,len(g))))
        stream.end()
if __name__=='__main__':main()