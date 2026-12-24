"""Recover all within-session prefix lengths from a closest older prompt and its LCP.
Checks against direct token comparisons from render_audit.py for every warm interval.
No raw language data, token identifiers, neural activations or GPU code.
"""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from audit import STATE,PAGE,ATT,write,rows
BYTE=2*ATT//PAGE

def matrices(out):
    views=pd.read_csv(out/'views.csv')
    result={}
    for s,b in views.groupby('session'):
        b=b.sort_values('turn')
        n=len(b)
        C=np.zeros((n,n),dtype='int32')
        for i,r in enumerate(b.itertuples()):
            assert i==r.turn
            C[i,i]=r.actual
            if i==0:continue
            j,e=int(r.all_prior_turn),int(r.all_prior_lcp)
            assert 0<=j<i and 0<=e<=min(r.actual,C[j,j])
            # j maximizes the LCP with i across *all* earlier prompts.
            C[i,:i]=C[:i,i]=np.minimum(e,C[j,:i])
            assert C[i,i-1]==r.original_lcp and C[i,:i].max()==e
            assert C[i,max(0,i-2):i].max()==r.two_prior_lcp
        result[s]=C
    checks=0
    for v in rows(out/'history_lcp.jsonl.gz'):
        i=v['turn']
        mat=result[v['session']]
        assert mat[i,v['start']:i].tolist()==v['lcp'],(v['session'],i)
        checks+=len(v['lcp'])
    assert checks>0
    return result,checks

def prior(C,i,ids):
    if not len(ids):return 0,0
    L=C[i,i]-1
    ends=C.diagonal()[ids]-1
    matches=np.minimum(L,np.minimum(C[i,ids],ends))
    att=int(max(matches))
    cp=max(att//PAGE*PAGE,int(ends[ends<=matches].max(initial=0)))
    return att,cp

def run(out):
    x=pd.read_csv(out/'plan.csv')
    v=pd.read_csv(out/'views.csv')
    M,checks=matrices(out)
    print('Verified cross-pairs',checks)
    tab=[];ind=[];stats=[]
    meta=pd.read_csv(out/'render_boundaries.csv')
    for s,g in x.groupby('session'):
        C=M[s]; w=int(g.warmup.iloc[0])
        vr=v[v.session==s].set_index('turn')
        assert ((vr.actual.to_numpy()==C.diagonal())).all()
        roles=vr.last_role.to_list()
        opts={'warm':[w],'all':list(range(w+1))}
        for r in [2,3,4,5,8,16,32,64]:
            opts['last'+str(r)]=list(range(max(0,w+1-r),w+1))
        opts['roles']=sorted({max(i for i in range(w+1) if roles[i]==role) for role in set(roles[:w+1])})
        opts['roles2']=sorted({i for role in set(roles[:w+1]) for i in [j for j in range(w+1) if roles[j]==role][-2:]})
        valid=meta[meta.session==s].set_index('turn').target.notna().to_dict()
        valids=[i for i in range(w+1) if valid[i]]
        opts['valid']=valids
        opts['valid4']=valids[-4:]
        opts['valid2']=valids[-2:]
        opts['valid_roles']=sorted({max(i for i in valids if roles[i]==role) for role in set(roles[i] for i in valids)})
        opts['contiguous']=list(range(1+max((j for j in range(w) if not valid[j]),default=-1),w+1))
        opts['early_anchor']=sorted(set([0,w]))
        for r in g.itertuples():
            u=r.turn
            A,R=prior(C,u,list(range(w)))
            av,rv=prior(C,u,valids[:-1])
            ac,rc=prior(C,u,opts['contiguous'][:-1])
            ind.append(dict(id=r.id,pre_A=A,pre_R=R,valid_A=av,valid_R=rv,cont_A=ac,cont_R=rc))
            assert max(R,r.W-r.exact)==r.W-r.exact_history
        for name,seed in opts.items():
            history=[]
            work=B=0
            warmatt=warm_edge=gdn=0
            for i in seed:
                a,t=prior(C,i,history)
                W=int(C[i,i]-1)
                work+=W-t;B+=STATE+2*ATT*((W+PAGE-1)//PAGE-a//PAGE)
                warmatt+=W//PAGE-a//PAGE
                warm_edge+=W%PAGE
                gdn+=1
                history.append(i)
            other_pages=(warmatt-int((C[w,w]-1)//PAGE))
            stats.append(dict(session=s,scenario=name,warm_n=len(seed),input_work=work,extra_full_pages=other_pages,
                              charge_if_warm_sent=B,seed_payload=warmatt*2*ATT+warm_edge*BYTE+gdn*STATE,
                              additional_anchors=len(seed)-1))
            for r in g.itertuples():
                i=r.turn
                a,t=prior(C,i,history)
                W=r.W
                B=STATE+2*ATT*((W+PAGE-1)//PAGE-a//PAGE)
                if name=='warm':assert B==r.wire and W-t==r.exact
                if name=='all':assert B==r.wire_history and W-t==r.exact_history
                tab.append(dict(session=s,id=r.id,scenario=name,seen=r.seen,end=r.end,end17=r.end17,
                         effective=W-t,wire=B,wire_slice=STATE+(W-a)*BYTE if t!=W else 0,
                         recovered_B=r.wire-B,recovered_tokens=r.exact-W+t))
                history.append(i)
    t=pd.DataFrame(tab);st=pd.DataFrame(stats)
    tt=[]
    for (name,b),g in t.groupby(['scenario','seen']):
        z=st[st.scenario==name]
        tt.append(dict(scenario=name,seen=b,n=len(g),W=g.effective.sum(),B=g.wire.sum(),packed_B=g.wire_slice.sum(),
                       extra_entries=z.additional_anchors.sum(),warm_work=z.input_work.sum(),warm_wire=z.charge_if_warm_sent.sum(),
                       seed_bytes=z.seed_payload.sum(),saved_B=g.recovered_B.sum(),saved_tokens=g.recovered_tokens.sum(),
                       requests_different=(g.recovered_B>0).sum()))
    write(ind,out,'before_warm');write(st,out,'warmup_cost')
    write(tt,out,'warmup_summary')
    write(t[(t.scenario.isin(['all','valid','valid2','valid4','valid_roles','contiguous','roles','last2','last4','warm'])) & t.id.isin(t[t.recovered_B>0].id)],out,'warmup_detail')
    print(pd.DataFrame(tt).query('seen==True').to_string(index=False))
    return pd.DataFrame(ind).set_index('id')
if __name__=='__main__':run(Path(sys.argv[1]))
