"""Historical-prefix and template audit. No latency or throughput estimates.

Inputs have no prompts. Optional source derivation in render_audit.py and views.py.
This script reads the published/derived lengths and the four original client streams.
Usage: python -B plan.py SNAPSHOT/tailguard-tcp-pilot-1p2d OUT [LENGTHS_DIRECTORY]
"""
from pathlib import Path
import math, json, sys, gzip, itertools
import numpy as np
import pandas as pd
from audit import STATE, PAGE, ATT, write, rows, sha

BYTE=2*ATT//PAGE
assert BYTE==20480 and STATE==3144*BYTE
REPS=6000
SEED=20261223
CUTS=[128,256,384,512,768,1024,1536,2048,3072,4096,8192,16384,32768]

def get_plan(root,stats,joined,sites=None):
    m=pd.DataFrame(rows(root/'tokens.jsonl.gz'))
    assert len(m)==3243 and m.target_tokens.isna().sum()==23
    m['id']=m.session+'-'+m.turn.astype(str)
    m['W']=m.prompt_tokens-1
    m['prev']=m.groupby('session').W.shift()
    m['prev_out']=m.groupby('session').target_tokens.shift()
    specs=json.loads((root/'intervals.json').read_bytes())
    iv=pd.DataFrame(specs)
    x=m.merge(iv[['session','phase','decode','warmup','first','stop_exclusive','calls']],on='session')
    x=x[x.turn.between(x['first'],x.stop_exclusive-1)].copy()
    assert len(x)==1661 and x.target_tokens.notna().all()
    x['target_tokens']=x.target_tokens.astype(int)
    x['prev']=x.prev.astype(int)
    x['prev_out']=x.prev_out.astype(int)
    obs=set()
    for p in [root,root/'diagnosis']:
        for a in ['A','B']:
            obs.update(i['id'] for i in rows(p/a/'client.jsonl.gz') if 'start' in i and not i['id'].startswith('warm'))
    assert obs==set(joined.id) and len(obs)==250
    x['seen']=x.id.isin(obs)
    x['end']=x.turn==x.stop_exclusive-1
    x['end17']=x.end&(x.target_tokens==17)
    assert x.end17.sum()==14 and x.loc[x.end17,'target_sha256'].nunique()==1
    d=pd.read_csv(stats/'render_boundaries.csv')
    assert (d.newline_merge.sum(),d.canonical_hit.sum(),d.alt_full_match.sum())==(3125,3125,3125)
    assert len(d)==3243 and d.in_plan.sum()==1661
    x=x.merge(d[d.in_plan==1],on=['session','turn'],validate='1:1')
    assert (x.prompt==x.prompt_tokens).all() and (x.target==x.target_tokens).all() and (x.lcp==x.prefix_tokens).all()
    x['stable']=x.lcp==x.prev
    for col in ['newline_merge','canonical_hit','alt_full_match']:
        assert (x[col]==x.stable).all()
    assert (x.lcp_with_output==x.lcp).all()
    hist={f"{r['session']}-{r['turn']}":r['lcp'] for r in rows(stats/'history_lcp.jsonl.gz')}
    assert len(hist)==1693 and all(len(hist[r.id])==r.turn-r.warmup for r in x.itertuples())
    lens=m.set_index('id').W.to_dict()
    cand=[]
    for row in x.itertuples():
        prior=hist[row.id]
        assert prior[-1]==row.lcp and max(prior)==row.best_lcp
        pairs=[(lens[f'{row.session}-{i}'],v) for i,v in enumerate(prior,row.warmup)]
        assert all(u<=min(row.W+1,h+1) for h,u in pairs)
        # Shared ATT pages can extend through earlier inputs. One token after
        # h(N-1) was computed on D; do not grant an exact checkpoint after it.
        match=min(row.W,max(v for _,v in pairs))
        paged=match//PAGE*PAGE
        act=[]
        for k in [0,1,2,3,8,10000]:
            avail=[z for z,l in pairs[-k:] if k>0 and z<=min(l,row.W)]
            act.append(row.W-max([paged]+avail))
        assert all(a>=b for a,b in zip(act,act[1:]))
        # Alternative views never change actual route or input in this script.
        sizes=math.ceil(row.W/PAGE)-paged//PAGE
        adjacent=math.ceil(row.W/PAGE)-min(row.lcp,row.W)//PAGE
        latest_exact=max([0]+[z for z,l in pairs if z<=min(l,row.W)])
        r=dict(id=row.id,latest_exact=latest_exact,best=match,base=row.W-paged,last_only=act[1],two=act[2],three=act[3],
               eight=act[4],exact=act[-1],ideal=row.W-match,adj=row.W-min(row.lcp,row.W)//PAGE*PAGE,
               pages=sizes,wire=STATE+2*ATT*sizes,wire_adj=STATE+2*ATT*adjacent,
               wire_byte=(STATE+BYTE*act[-1] if act[-1] else 0),
               lower_kv=BYTE*act[-1],one_grid=BYTE*(row.W-paged)+STATE,
               reads=BYTE*(row.W-act[-1])+(STATE if act[-1]<row.W else 0),
               area=act[-1]*(2*row.W-act[-1]+1)//2,
               perfect_next=(row.canonical_replay if row.canonical_hit else 0),
               tool_only=row.W-row.canonical if row.canonical_hit else act[-1],
               # h(N-1) at the unmodified prompt was already constructed by the producer.
               checkpoint_extra=0 if row.W%PAGE==0 else STATE+BYTE*(row.W%PAGE))
        if row.canonical_hit:
            assert r['tool_only']+r['perfect_next']==act[-1] and row.canonical_replay==row.prev_out
        assert act[0]==r['base'] and r['ideal']<=act[-1]<=r['base']<=r['adj'] and min(r['tool_only'],r['exact'])>=0
        cand.append(r)
    x=x.merge(pd.DataFrame(cand),on='id',validate='1:1')
    if (stats/'views.csv').exists():
        a=pd.read_csv(stats/'views.csv')
        a=a[a.warm_lcp.notna()]
        x=x.merge(a[['session','turn','last_role','prev_role','generated_submit','replaces','nonempty_reasoning',
                    'all_prior_lcp','all_prior_turn','all_prior_legal','standard_legal','shadow_legal','open_legal',
                    'warm_lcp','shadow_lcp','open_lcp','keep_len','keep_best','shadow_needed','prior_action_empty']],
                  on=['session','turn'],validate='1:1')
        assert len(x)==1661 and (x.standard_legal==x.W-x.exact).all()
        assert (x.warm_lcp==x.best_lcp).all()
        x['wire_history']=STATE+2*ATT*((x.W+PAGE-1)//PAGE-np.minimum(x.W,x.all_prior_lcp)//PAGE)
        x['exact_history']=x.W-x.all_prior_legal
        x['shadow_work']=x.W-x[['standard_legal','open_legal','shadow_legal']].max(axis=1)
        x['keep_work']=x.keep_len-1-np.minimum(x.keep_len-1,x.keep_best)
        x['keep_actual']=x.W-x.best
        assert (x.exact_history<=x.exact).all() and (x.wire_history<=x.wire).all()
    if sites is not None:
        x['origin']=x.session.map(sites)
    return m,x,hist

def audit_views(stats,x,out):
    z=pd.read_csv(stats/'views.csv')
    z['prev']=z.groupby('session').actual.shift()
    c=z[z.prev.notna()].copy()
    c['path']=c.prev_role+'_'+c.last_role
    c['large']=c.actual-1-c.all_prior_lcp>8192
    c['broken']=c.prev-1!=c.original_lcp
    c['clean']=(c.replaces==0)
    c['new']=c.last_role=='user'
    c['mass']=(c.actual-1-c.all_prior_lcp).clip(lower=0)
    c['keep_mass']=(c.keep_len-1-c.all_kept_lcp).clip(lower=0)
    c['loss']=c.mass-c.keep_mass
    c['positive_shadow_gain']=(c.all_alt_lcp-c.all_prior_lcp).clip(lower=0)
    data=[]
    for group,v in [('all',c),('prior_target',c[c.prior_output_valid==1]),('no_replace',c[c.clean]),
                    ('submit',c[c.generated_submit==1]),('non_submit',c[c.generated_submit!=1]),
                    ('formal',c[c.warm_lcp.notna()]),('outside',c[c.warm_lcp.isna()])]+list(c.groupby('path')):
        data.append(dict(group=group,n=len(v),sessions=v.session.nunique(),new_user=v.new.sum(),
              clean=v.clean.sum(),breaks=v.broken.sum(),large=v.large.sum(),empty=v.prior_action_empty.sum(),
              submits=v.generated_submit.sum(),mass=v.mass.sum(),keep_mass=v.keep_mass.sum(),
              diff=v.loss.sum(),nonempty=v.nonempty_reasoning.sum(),positive_shadow_gain=v.positive_shadow_gain.sum()))
    write(data,out,'view_changes')
    print(pd.DataFrame(data).to_string(index=False))
    print('formal shadow all',x.shadow_needed.sum(),x.exact.sum()-x.shadow_work.sum())
    print('all differ',x.loc[x.wire!=x.wire_history,['id','wire','wire_history','best','all_prior_lcp']].to_string(index=False))


def resampling(name,v,outrows):
    facts=v.assign(count=1,short=(v.exact<=512).astype(int),micro=(v.base<=512).astype(int),
            saved=v.wire*(v.exact<=512),effort=v.exact*(v.exact<=512),heavy=(v.exact>8192)*v.exact,
            savings=v.base-v.exact,stable=v.stable.astype(int),miss=v.exact*(~v.stable))
    cols=['count','short','micro','wire','saved','exact','effort','heavy','savings','base','stable','miss']
    vmat=facts.groupby('session')[cols].sum().to_numpy(dtype=float)
    rng=np.random.default_rng(SEED)
    agg=vmat.sum(axis=0)
    clusters=rng.integers(0,len(vmat),size=(REPS,len(vmat)))
    M=vmat[clusters].sum(axis=1)
    drop=agg-vmat
    for metric,num,den in [('stable',10,0),('le512_exact',1,0),('le512_page',2,0),('le512_B',4,3),
                      ('le512_work',6,5),('gt8192_work',7,5),('cut',8,9),('unstable_work',11,5)]:
        frac=M[:,num]/M[:,den]
        one=drop[:,num]/drop[:,den]
        outrows.append(dict(group=name,metric=metric,n_sessions=len(vmat),
               ratio=agg[num]/agg[den],reps=REPS,seed=SEED,
               mean_by_session=np.mean(vmat[:,num]/vmat[:,den]),
               boot025=np.quantile(frac,.025),boot975=np.quantile(frac,.975),
               drop_min=one.min(),drop_max=one.max()))

def main():
    root,out=map(Path,sys.argv[1:3])
    stats=Path(sys.argv[3]) if len(sys.argv)>3 else out
    joined=pd.read_csv(out/'joined.csv')
    cfg=json.loads((root.parent/'configs'/'swe-pro-rdma-32.json').read_bytes())
    sites={'swe-%02d'%i:q['source_run'] for i,q in enumerate(cfg['sessions'])}
    m,x,hist=get_plan(root,stats,joined,sites)
    y=joined.merge(x[['id','wire','wire_adj','best','lcp','exact','base','target_tokens']],on='id',validate='m:1')
    assert len(y)==len(joined) and (y.output==y.target_tokens).all()
    assert (y.wire_B==y.wire).all() and (y.d_hits_r0==y.best//PAGE).all() and (y.d_hits_r1==y.best//PAGE).all()
    assert all(x.three==x.exact) and x.query('end17').seen.sum()==0
    print('observed all',len(y),y.id.nunique())
    checks=[]
    for (s,a),v in y.groupby(['series','arm'],sort=False):
        checks.append(dict(series=s,arm=a,n=len(v),adj_correct=(v.wire_adj==v.wire_B).sum(),
                    any_correct=(v.wire==v.wire_B).sum(),
                    p_same_d=((v.p_hit==v.d_hits_r0*PAGE)&(v.p_hit==v.d_hits_r1*PAGE)).sum(),
                    preemptions_extra_work=(v.p_work-v.p_first_work).sum(),wire=v.wire_B.sum(),
                    exact_if_retained=v.exact.sum(),base=v.base.sum(),p_work=v.p_work.sum(),
                    actual_P_first=v.p_first_work.sum()))
    write(checks,out,'plan_fit')
    z=pd.read_csv(stats/'render_boundaries.csv')
    print('observed, plan',x.seen.sum(),len(x),x.end17.sum(),x.stable.sum())
    print('computed',x[['base','exact','last_only','two','three','ideal','wire','adj','reads','wire_byte']].sum())
    if 'shadow_work' in x:audit_views(stats,x,out)
    summary=[]; curves=[];robust=[]
    subsets=[
        ('plan',x),('seen',x[x.seen]),('unseen',x[~x.seen]),('no_end',x[~x.end]),
        ('end',x[x.end]),('end17',x[x.end17]),('no_end17',x[~x.end17]),
        ('stable',x[x.stable]),('other',x[~x.stable]),('first',x[x.turn==x['first']]),
        ('no_first',x[x.turn!=x['first']]),('no_first_or_end',x[(x.turn!=x['first'])&~x.end]),
        ('over8k',x[x.exact>8192]),('over32k',x[x.exact>32768]),('long',x[x.W>65536]),
        ('prior_warning',x[x.tool_gap_s==0]),
        ('prior_warning_nonend',x[(x.tool_gap_s==0)&~x.end])]
    for k in ['phase','decode','origin']:
        subsets.extend(x.groupby(k))
    for name,v in subsets:
        r=dict(group=name,n=len(v),sessions=v.session.nunique(),mismatch=(~v.stable).sum(),
               gains=(v.best_gain>0).sum(),ends=v.end.sum(),gt8k=(v.exact>8192).sum(),
               gt8k_mass=v.exact[v.exact>8192].sum()/v.exact.sum(),one_page=(v.pages==1).sum())
        for key in ['target_tokens','W','prev_out','adj','base','last_only','two','three','exact','ideal',
                    'wire_adj','wire','wire_byte','reads','area','perfect_next','tool_only','checkpoint_extra',
                    'exact_history','wire_history','shadow_work','shadow_needed','keep_work','keep_actual']:
            if key not in v:continue
            r[key]=int(v[key].sum())
        for key in ['base','exact','tool_only','target_tokens','W','tool_gap_s','wire','wire_byte']:
            for q in [.5,.9,.95,.99]:
                r[key+'_p'+str(int(100*q))]=v[key].quantile(q)
        summary.append(r)
        if name in ('plan','seen','unseen','no_end','no_end17','no_first_or_end','stable'):
            resampling(name,v,robust)
        for limit in CUTS:
            for how in ['base','last_only','exact','tool_only','ideal','exact_history']:
                if how not in v:continue
                z=v[how]<=limit
                rec=dict(group=name,kind=how,limit=limit,n=int(z.sum()),fraction=z.mean())
                for fld in ['wire','wire_byte','target_tokens','W',how,'area','reads','wire_history']:
                    if fld not in v:continue
                    rec[fld if fld!=how else 'work']=v.loc[z,fld].sum()
                    rec[(fld if fld!=how else 'work')+'_fraction']=v.loc[z,fld].sum()/v[fld].sum() if v[fld].sum() else None
                curves.append(rec)
    write(robust,out,'plan_resample')
    write(summary,out,'plan_groups')
    write(curves,out,'budget_curve')
    page=[]
    for G in [1,16,32,64,128,256,512,1024,2048,4096]:
        units=(x.W+G-1)//G-x.best//G
        for how in ['grid','end']:
            cost=x.W-x.best//G*G
            if how=='end':cost=np.minimum(cost,x.W-x.latest_exact)
            # Trajectory only. Working-set capacity is not kept constant when G changes.
            b=STATE+BYTE*G*units
            page.append(dict(G=G,restore=how,total=cost.sum(),p50=cost.median(),p95=cost.quantile(.95),
                         wire_units_B=b.sum(),n_le512=(cost<=512).sum(),n_le1024=(cost<=1024).sum(),
                         B_le512=b[cost<=512].sum(),B_le1024=b[cost<=1024].sum()))
    write(page,out,'granularity')
    groups=x.groupby('session')
    sc=groups[['wire','wire_byte','base','exact','ideal','target_tokens','tool_gap_s','W','checkpoint_extra']].sum()
    sc['n']=groups.size();sc['W_max']=groups.W.max()
    sc['warm_W']=groups.prev.first();sc['full_pages_added']=((x.W//PAGE)-(x.best//PAGE)).groupby(x.session).sum()
    sc['warm_pages']=sc.warm_W//PAGE
    sc['zero_gap']=(x.tool_gap_s==0).groupby(x.session).sum()
    sc['gt8k']=(x.exact>8192).groupby(x.session).sum()
    write(sc.reset_index(),out,'sessions')
    remove=['prompt_sha256','target_sha256','prompt','target','in_plan','lcp_with_output','prev_full']
    write(x.drop(columns=remove),out,'plan')
    src=[dict(file=str(p.relative_to(root.parent)),sha256=sha(p)) for p in [root/'tokens.jsonl.gz',
        root/'intervals.json',root/'workload.py',root/'replay.py',root/'host_tcp.py',root/'hybrid.py',
        root.parent/'configs'/'swe-pro-rdma-32.json',root.parent/'pd_kv_transfer_opt'/'workloads'/'swe_pro_rdma.py']]
    write(src,out,'plan_sources')

if __name__=='__main__':main()
