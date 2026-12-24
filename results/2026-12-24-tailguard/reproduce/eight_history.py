"""Cross-check the December 2 full SWE run and the December 22 prompt series.
No counterfactual completion time is imputed. Timed observations are read from the archive.
Bytes use TP2 total payload, decimal GB, W=N-1. CPU logic, no model or cluster needed.
python -B eight_history.py SNAPSHOT/tailguard-tcp-pilot-1p2d OUT
"""
from pathlib import Path
import itertools,json,sys,hashlib
import numpy as np,pandas as pd
from audit import STATE,ATT,PAGE,rows,write,sha
BYTE=ATT*2//PAGE
assert BYTE==20480 and STATE==3144*BYTE
ORIG='results/2026-12-02-swe-rdma-workload-search'

def build(g):
    """Recover every pairwise LCP with no access to tokens. If earlier k maximizes
    LCP(i,k), then LCP(i,j) = min(LCP(i,k),LCP(k,j)) for every earlier j.
    A longer common prefix at equality would contradict maximality of k."""
    c=np.zeros((len(g),len(g)),dtype='int64')
    for i,r in enumerate(g.itertuples()):
        assert i==r.turn and r.prompt_tokens==r.actual
        if i:
            k=int(r.all_prior_turn)
            assert 0<=k<i
            c[i,:i]=np.minimum(c[k,:i],int(r.all_prior_lcp))
            c[:i,i]=c[i,:i]
            assert c[i,i-1]==r.prefix_tokens and c[i,max(i-2,0):i].max()==r.two_prior_lcp
        c[i,i]=r.actual
    return c

def source(root,out):
    orig=root.parent/ORIG
    a=orig/'search-summary.json';b=orig/'workloads/plans/swe-pro-rdma-32.json'
    r=json.loads(a.read_bytes())['cohorts'][0]
    q=json.loads(b.read_bytes());e=r['eligibility_run']
    assert sha(b)==r['plan_sha256'] and r['workload_sha256']==q['workload_sha256']
    assert r['tag']=='original' and e['requests']==q['requests']==3243
    assert r['frozen_selection_sha256']==q['selection_sha256']==sha(root.parent/'configs/swe-pro-rdma-32.json')
    m=pd.DataFrame(rows(root/'tokens.jsonl.gz')).merge(pd.read_csv(out/'views.csv'),on=['session','turn'],validate='1:1')
    assert m.prompt_tokens.sum()==q['total_prompt_tokens']==e['input_tokens']
    assert m.prefix_tokens.sum()==q['adjacent_prefix_tokens']
    assert abs(m.tool_gap_s.sum()-q['archived_tool_seconds'])<1e-4
    assert len(m)==3243 and m.target_tokens.isna().sum()==23
    parts=[];LCP={};ref=[]
    for a0 in q['sessions']:
        s=a0['session_id']
        g=m[m.session==s].sort_values('turn').copy()
        h=hashlib.sha256(b''.join(map(bytes.fromhex,g.prompt_sha256))).hexdigest()
        assert h==a0['ordered_prompt_sha256'] and len(g)==a0['calls']
        ref.append(dict(session=s,n=len(g),first=a0['root_s'],ordered_prompt_sha256=h,inputs=g.prompt_tokens.sum(),
                    gaps=g.tool_gap_s.sum(),target_known=g.target_tokens.count(),known_out=g.target_tokens.sum()))
        c=build(g);LCP[s]=c
        w=g.prompt_tokens.to_numpy()-1
        g['W']=w
        lengths=np.tril(np.minimum(np.minimum(c,w[None,:]),w[:,None]),-1)
        legal=np.where(lengths==w[None,:],lengths,lengths//PAGE*PAGE)
        g['L']=lengths.max(1);g['X']=legal.max(1)
        assert np.array_equal(g.L.values,np.minimum(w,g.all_prior_lcp.fillna(0).to_numpy()))
        assert (g.all_prior_legal.fillna(g.X)==g.X).all()
        g['A']=np.r_[0,np.diag(lengths,-1)]
        g['old']=np.r_[0,w[:-1]]
        g['gid']=len(g)-1-g.turn
        parts.append(g)
    m=pd.concat(parts,ignore_index=True)
    m['id']=m.session+'-'+m.turn.astype(str)
    m['pages']=(m.W+PAGE-1)//PAGE-m.L//PAGE
    m['wire']=STATE+2*ATT*m.pages
    m['exact']=m.W-m.X
    m['base']=m.W-m.L//PAGE*PAGE
    m['byte']=STATE+BYTE*m.exact
    m['end17']=m.target_tokens.eq(17)&m.generated_submit.eq(1)
    assert m.end17.sum()==21 and not np.any(m.end17 & (m.gid>0))
    assert m.W.sum()==e['P_local_APC_tokens']+e['P_newly_computed_tokens']+e['P_external_cache_tokens']
    assert m.W.sum()==e['D_local_APC_tokens']+e['D_supply']['D_external_tokens']
    assert (e['D_local_APC_tokens']%PAGE)==0
    assert e['matched_P_to_D_descriptor_bytes']==len(m)*STATE+ATT*2*(((m.W+PAGE-1)//PAGE).sum()-e['D_local_APC_tokens']//PAGE)
    return m,LCP,e,ref,[(s.name,sha(s)) for s in (a,b,root/'tokens.jsonl.gz',root.parent/'configs/swe-pro-rdma-32.json')]

def step(o,l):
    """Available endpoint plus the last two aligned checkpoints for a version."""
    if not o:return (0,0,0)
    if l==o:return (o,o,o)
    b=l//PAGE*PAGE
    return (0,b if b==o//PAGE*PAGE else 0,b if b>=o//PAGE*PAGE-PAGE else 0)

def walk(g,c,route='break',pct=50):
    # g indexes a contiguous subchain of the original session. Never check future text or lengths.
    w=g.W.to_numpy()
    idx=g.turn.to_numpy()
    hist=[-1,-1];cur=0
    records=[]
    for i,r in enumerate(g.itertuples()):
        l=[min(int(c[idx[t],idx[i]]),int(w[t]),int(w[i])) if t>=0 else 0 for t in hist]
        a=[step(int(w[t]) if t>=0 else 0,L) for t,L in zip(hist,l)]
        if i:assert l[cur]==r.A and hist[cur]==i-1
        same=not i or 100*l[cur]>=pct*min(w[i-1],w[i])
        if route=='break':p=cur if same else 1-cur
        elif route=='closest':p=cur if l[cur]>=l[1-cur] else 1-cur
        elif route=='round':p=i%2
        elif route=='shape':p=int(r.user_n>1)
        elif route=='role':p=int(r.last_role=='user')
        elif route=='pin':p=0
        else:raise ValueError(route)
        old=int(w[hist[p]]) if hist[p]>=0 else 0
        one=l[p]//PAGE*PAGE
        here=old if old and l[p]==old else one
        both=[(int(w[t]) if t>=0 and int(w[t])==z else z//PAGE*PAGE) for t,z in zip(hist,l)]
        records.append(dict(id=r.id,i=i,side=p,switch=int(i>0 and p!=cur),prev=int(idx[hist[p]]) if hist[p]>=0 else -1,
             sent_head=old,att_hit=l[p],local=here,local_grid=one,latest=l[cur] if i else 0,
             both_att=max(l),both_exact=max(both),endpoint=a[p][0],anchor1=a[p][1],anchor2=a[p][2]))
        hist[p]=i;cur=p
    return records

def streams(m,c,which):
    # Warm one local seed per independent fragment, DO NOT inherit any earlier prompt.
    # All rows are retained for full. Failed/unknown output turns break forced replay.
    for s,g in m.groupby('session'):
        if which=='full':yield g
        elif which=='valid':
            q=[]
            for j,r in g.iterrows():
                if pd.isna(r.target_tokens):
                    if len(q)>=2:yield g.loc[q]
                    q=[]
                else:q.append(j)
            if len(q)>=2:yield g.loc[q]
        elif which=='formal':
            a=g[g.is_formal]
            yield g[(g.turn>=a.turn.min()-1)&(g.turn<=a.turn.max())]
        elif which in ('pilotA','pilotB'):
            a=g[g[which]]
            yield g[(g.turn>=a.turn.min()-1)&(g.turn<=a.turn.max())]

def cohorts(m,c,which):
    for g in streams(m,c,which):
        s=g.session.iat[0];w=g.W.to_numpy()
        h=c[s][np.ix_(g.turn.values,g.turn.values)]
        z=np.tril(np.minimum(np.minimum(h,w[:,None]),w[None,:]),-1)
        assert np.array_equal(np.diag(z,-1),g.A.values[1:])
        v=g.copy()
        v['oracle']=np.where(z==w[None,:],z,z//PAGE*PAGE).max(1)
        v['oracle_grid']=z.max(1)//PAGE*PAGE
        v['oracle_att']=z.max(1)
        yield v

def combined(groups,c,route='break',pct=50):
    out=[]
    for g in groups:
        r=pd.DataFrame(walk(g,c[g.session.iat[0]],route,pct))
        out.append(g.merge(r,on='id',validate='1:1'))
    a=pd.concat(out,ignore_index=True)
    assert (a.local<=a.oracle).all() and (a.both_exact<=a.oracle).all()
    assert (a.endpoint<=a.anchor1).all() and (a.anchor1<=a.anchor2).all() and (a.anchor2<=a.local).all()
    return a

def total(u,group):
    x=u.W-u.local
    base=u.W-u.oracle
    return dict(group=group,n=len(u),chains=u.session.nunique(),known=u.target_tokens.count(),
      known_out=int(u.target_tokens.sum()),input_W=u.W.sum(),moved=u.switch.sum(),
      input_ID_B=4*(u.W+1).sum(),unknown=u.target_tokens.isna().sum(),
      ref_compute=base.sum(),input_compute=x.sum(),extra=(x-base).sum(),
      area=(x*(2*u.W-x+1)//2).sum(),grid=(u.W-u.local_grid).sum(),ref_grid=(u.W-u.oracle_grid).sum(),
      miss_history=(u.both_exact!=u.oracle).sum(),hit_loss=(u.oracle-u.both_exact).sum(),
      miss_branch=(u.local!=u.oracle).sum(),miss_attention=(u.both_att!=u.oracle_att).sum(),
      hit_attention_loss=(u.oracle_att-u.both_att).sum(),
      cold_read_B=(u.local*BYTE+(u.local>0)*STATE).sum(),
      delivered_at1=(u.side==1).sum(),compute_at1=x[u.side==1].sum(),
      out_at1=int(u.target_tokens[u.side==1].sum()),endpoint_work=(u.W-u.endpoint).sum(),
      anchor1_work=(u.W-u.anchor1).sum(),anchor2_work=(u.W-u.anchor2).sum())

def packed(w,h,align):
    # Read full lanes on both boundaries. Invalid suffix lanes zero-filled before storage.
    pos=((w+align-1)//align-h//align)*align
    return STATE+pos*BYTE

def archive(m,e):
    y=e['successful_output_tokens'];span=e['offer_to_drain_s']
    assert abs(y/span-e['output_tokens_per_s'])<1e-8
    return dict(n=e['requests'],output=y,span_s=span,tps=y/span,root_prompt=m.prompt_tokens.sum(),
        p_apc=e['P_local_APC_tokens'],p_external=e['P_external_cache_tokens'],p_work=e['P_newly_computed_tokens'],
        d_apc=e['D_local_APC_tokens'],d_external=e['D_supply']['D_external_tokens'],
        payload=e['matched_P_to_D_descriptor_bytes'],p_tx=e['net_summary_by_host']['P']['TX']['total_wire_bytes'],
        get=e['Store_GET_by_reader_and_source_coverage']['P']['logical_payload_bytes'],
        tt50=e['TTFT_from_ready_s']['p50_s'],tt90=e['TTFT_from_ready_s']['p90_s'],
        p50=e['request_phases_s']['P_HTTP_s']['p50'],p95=e['request_phases_s']['P_HTTP_s']['p95'],
        d50=e['D_supply']['D_alloc_to_KV_ready_s']['p50'],d95=e['D_supply']['D_alloc_to_KV_ready_s']['p95'],
        stop=e['finish_reasons']['stop'],length=e['finish_reasons']['length'])

def ledger(a,archive,evidence):
    t=archive['span_s']
    def row(name,k,size,hit=-1,counts=None):
        s=int(np.sum(size))
        evidence.append(dict(view=name,align=k,bytes=s,need_Gbps=8*s/t/1e9,free_s_at1=t-8*s/1e9,
                    pct_of_1=8*s/t/1e7,hit=hit,tps_link_ceiling_at1=archive['output']*1e9/(8*s),
                    per_job_gt_1=(counts>125000000).sum() if counts is not None else -1))
    row('dec02_measured',0,archive['payload'])
    assert len(a)==3243 and np.array_equal(a.L,a.oracle_att)
    for k in (1,8,32,64,128,256,512,1024,2048):
        for name,h in [('all_pages',a.oracle_grid),('all_bytes',a.oracle_att),
                ('last',a.A),('last_and_pages',np.maximum(a.A,a.oracle_grid)),
                ('all_exact',a.oracle),('two_both',a.both_exact),('last_in_branch',a.local),
                ('endpoint',a.endpoint),('anchor1',a.anchor1),('anchor2',a.anchor2)]:
            z=packed(a.W,h,k)
            if name=='all_pages' and k==PAGE:assert np.array_equal(z,a.wire)
            row(name,k,z,int(h.sum()),z)
    assert a.wire.sum()==465085890560
    assert (a.anchor2==a.local).all()

def main():
    root,out=map(Path,sys.argv[1:3])
    m,c,e,ref,files=source(root,out)
    old=archive(m,e)
    print('Archived 2P2D, original SWE input, no matched comparison',old,flush=True)
    write([old],out,'eight_archive');write(ref,out,'eight_identity')
    write([dict(file=f,sha256=h) for f,h in files],out,'eight_source')
    orig=pd.read_csv(out/'plan.csv')
    m['is_formal']=m.id.isin(orig.id)
    measured=pd.read_csv(out/'joined.csv')
    for a0 in 'AB':
        m['pilot'+a0]=m.id.isin(measured[(measured.series=='pilot')&(measured.arm==a0)].id)
    cases=[];sensitivity=[];details=[];b=[];pairs=[]
    for which in ['full','valid','formal','pilotA','pilotB']:
        groups=list(cohorts(m,c,which))
        a=combined(groups,c)
        if which=='full':
            assert np.array_equal(a.side,(a.user_n>1).astype(int))
            assert (a.W-a.oracle).sum()==5955992 and (a.W-a.local).sum()==5976472
            assert np.array_equal(a.both_exact,a.oracle)
            assert np.array_equal(a.both_att,a.oracle_att)
            ledger(a,old,b)
            hold=a.groupby(['session','side']).W.max().reset_index()
            hold['padded']=((hold.W+2047)//2048)*2*ATT
            hold['payload_cap']=hold.padded+3*STATE
            write(hold,out,'eight_hold')
            print('distinct heads, conservative union of per-head maxima',len(hold),hold.padded.sum()/2**30,hold.payload_cap.sum()/2**30)
            k=a.merge(orig[['id','base','exact']],on='id',suffixes=('','_orig'))
            assert (k.base<=k.base_orig).all() and (k.exact<=k.exact_orig).all()
        if which=='formal':
            v=a[a.i>0].merge(orig[['id','base','exact']],on='id',suffixes=('','_orig'))
            assert len(v)==1661 and (v.W-v.oracle==v.exact_orig).all() and (v.W-v.oracle_grid==v.base_orig).all()
        x=a if which=='full' else a[a.i>0]
        if which in ('pilotA','pilotB'):assert len(x)==m[which].sum()
        if which=='valid':assert x.target_tokens.notna().all() and (x.prior_output_valid==1).all()
        for k,r in [('include',x),('except17',x[~x.end17]),('nonterminal',x[x.gid>0]),
            ('observed',x[(x.i>0)&(x.prior_output_valid==1)&x.target_tokens.notna()&~x.end17]),
            ('nonterminal_observed',x[(x.i>0)&(x.prior_output_valid==1)&x.target_tokens.notna()&(x.gid>0)])]:
            for site,z in [('both',r),('base',r[r.side==0]),('alternate',r[r.side==1])]:
                cases.append(dict(cohort=which,site=site,**total(z,k)))
        details.append(a['id session turn W target_tokens i old A user_n gid prior_output_valid end17 oracle oracle_att oracle_grid side switch prev sent_head att_hit local local_grid both_att both_exact endpoint anchor1 anchor2'.split()].copy().assign(cohort=which))
        for route in ['pin','round','closest','role','shape','break']:
            for pct in ([2,5,10,15,20,25,40,50,60,75,90,95,99,100] if route=='break' else [50]):
                z=a if route=='break' and pct==50 else combined(groups,c,route,pct)
                if which!='full':z=z[z.i>0]
                for test,v in [('all',z),('except17',z[~z.end17])]:
                    sensitivity.append(dict(cohort=which,route=route,pct=pct,**total(v,test)))
        for (s,i),g in a.groupby(['session','side']):
            pairs.append(dict(cohort=which,session=s,side=i,**total(g if which=='full' else g[g.i>0],'all')))
    write(sensitivity,out,'eight_methods');write(cases,out,'eight_groups')
    write(pairs,out,'eight_by_session');write(b,out,'eight_network')
    write(pd.concat(details,ignore_index=True),out,'eight_steps')
    print(pd.DataFrame(cases).query("site=='both' and group in ['include','except17','observed']")[
        'cohort group n input_compute ref_compute extra delivered_at1 compute_at1 out_at1 miss_history'.split()].to_string(index=False))
if __name__=='__main__':main()