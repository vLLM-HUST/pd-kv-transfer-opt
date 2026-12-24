"""Span the 23 missing targets without artificial resets. Content-only diagnostic.
This is NOT a valid execution stream. Raw prompt material is not required.
python -B bridge_cuts.py OUT
"""
from branch_menus import split,menus,check,solve as op
from cut_witness import *
from cut_check import incidence,solve
def prepare(out):
    raw=pd.read_csv(out/'eight_steps.csv').query("cohort=='full'")
    v=pd.read_csv(out/'views.csv').rename(columns={'original_lcp':'prefix_tokens'})
    v['prompt_tokens']=v.actual
    C={s:build(g) for s,g in v.groupby('session')}
    return raw,C
def newcs(raw,C,tag='trim',unknown=0):
    cls=[]
    z=raw.copy()
    if unknown==0:z=z[z.target_tokens.notna()]
    else:z.target_tokens=z.target_tokens.fillna(unknown)
    z=z if tag=='all' else z[~z.end17] if tag=='trim' else z[z.gid>0]
    for s,g in z.groupby('session'):
        g=g.reset_index(drop=True)
        h=C[s][np.ix_(g.turn,g.turn)];w=g.W.to_numpy();c=np.minimum(np.minimum(h,w[:,None]),w[None,:])
        u=(w-np.tril(c,-1).max(1));u[0]=0
        y=g.target_tokens.to_numpy(dtype=int,copy=True);y[0]=0
        assert np.all(np.minimum(h,w[:,None])==c) and g.turn.iat[0]==0
        cls.append(Chain(tag,len(cls),g,w,c,np.where(c==w[None,:],c,0),c//2048*2048,u,y))
    return cls
def evaluate(folder,full=False):
    raw,C=prepare(folder)
    values=[];results=[];chosen=[];detail=[]
    for tag in ['trim','all','nonterminal']:
        for unknown in ([0,1,160,504,2048] if tag=='trim' else [0]):
            cls=newcs(raw,C,tag,unknown);p=incidence(cls)
            parts,log=split(cls)
            for q in ([.05,.10,.15,.25,.50] if not unknown and full else [.10]):
                z,_=solve(p,q)
                print(tag,unknown,q,z['jobs'],z['positions'],z['output'],z['limit'],z['lo_share'],flush=True)
                values.append(dict(filter=tag,fill=unknown,branches=len(parts),**z))
            if unknown:continue
            v=pd.DataFrame(menus(parts))
            for method,menu in [('whole',v[v.k==0]),('first',v[(v.cut<=1)&(v['style']!='in')]),('all_options',v)]:
                a,g=op(menu,'near' if method=='whole' else 'lane_B',near=1.1 if method=='whole' else .60,limit=90)
                rec=dict(filter=tag,method=method,**a)
                if g is not None:
                    b,r=check(cls,parts,g);rec.update(b)
                    chosen.append(g.assign(method=method))
                    detail.extend([dict(**x,method=method) for x in r])
                print(tag,method,a['status'],rec.get('near'),rec.get('lane_B'),rec.get('k'),flush=True)
                results.append(rec)
    write(values,folder,'bridge_bound')
    write(results,folder,'bridge_summary')
    write(pd.concat(chosen),folder,'bridge_choices')
    write(detail,folder,'bridge_steps')
if __name__=='__main__':evaluate(Path(sys.argv[1]),'--full' in sys.argv)