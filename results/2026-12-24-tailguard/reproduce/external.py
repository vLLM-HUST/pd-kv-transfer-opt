"""Aggregate-only analysis of TraceLab v0.0.1. Data CC BY 4.0, Kan Zhu et al.
Download syfi_coding_trace.jsonl.gz from the URL below. No external service needed thereafter.
python -B external.py syfi_coding_trace.jsonl.gz OUT
"""
from pathlib import Path
import gzip, hashlib, json, sys
import numpy as np
import pandas as pd
from audit import write

URL='https://github.com/uw-syfi/TraceLab/releases/download/v0.0.1/syfi_coding_trace.jsonl.gz'
SHA='9d265eae69a31cae203848bea936f018148eed7ca8bf56050c5abe96da0b4e6b'
NREP=4000
SEED=20261223

def read(f):
    assert hashlib.sha256(f.read_bytes()).hexdigest()==SHA
    keep={'provider':'provider','session_id':'sess','round_index':'i','trace_key':'key','user':'user',
          'input_tokens_total':'L','prefix_tokens':'H','newly_append_tokens':'A','output_tokens':'O',
          'first_input_event_type':'event','model':'model'}
    with gzip.open(f,'rt',encoding='utf-8') as fd:
        d=pd.DataFrame.from_records(([r[k] for k in keep] for r in map(json.loads,fd)),columns=list(keep.values()))
    assert len(d)==357161 and d.user.nunique()==43
    assert d.L.sum()==54898360619 and d.A.sum()==2335513253 and d.O.sum()==186943996
    assert (d.L==d.H+d.A).all() and (d[['L','H','A','O']]>=0).all().all()
    return d

def tab(name,v,rows,grid,groups):
    assert (v.A>0).all()
    a=v.A.to_numpy(dtype=np.int64)
    L=v.L.to_numpy(dtype=np.int64)
    h=v.H.to_numpy(dtype=np.int64)
    y=v.O.to_numpy(dtype=np.int64)
    n=len(v)
    stats=dict(group=name,n=n,sessions=v.sess.nunique(),users=v.user.nunique(),input=L.sum(),
               prefix=h.sum(),append=a.sum(),output=y.sum(),prefix_weighted=h.sum()/L.sum(),
               prefix_unweighted=(h/L).mean(),p95hit=(h/L>=.95).mean(),avg_append=a.mean(),
               median_append=np.median(a),p90_append=np.quantile(a,.9),p99_append=np.quantile(a,.99),
               median_output=np.median(y),max_append=a.max(),gt8192_n=(a>8192).sum(),
               gt8192_mass=a[a>8192].sum()/a.sum(),gt8192_output=y[a>8192].sum()/y.sum())
    rows.append(stats)
    for k in [128,256,512,1024,2048,4096,8192,16384,32768]:
        z=a<=k
        # No assertion about provider architecture or actual PD layout.
        # F is an assumed per-handoff overhead in attention-token-equivalents.
        r=dict(group=name,limit=k,n=int(z.sum()),share=z.mean(),work=a[z].sum()/a.sum(),
               output=y[z].sum()/y.sum(),inputs=L[z].sum()/L.sum())
        for F in (0,256,1024,3144,8192):
            r['payload_F'+str(F)]=(a[z].sum()+F*z.sum())/(a.sum()+F*n)
        grid.append(r)
    # Cluster resampling reports composition sensitivity only, not generalizability.
    for level in ('user','sess'):
        b=v.assign(one=1,le=(v.A<=1024).astype(int),small=v.A*(v.A<=1024),
                   gt=(v.A>8192).astype(int),large=v.A*(v.A>8192)).groupby(level,sort=True)[
                        ['one','le','small','A','gt','large']].sum().to_numpy()
        g=len(b)
        rng=np.random.default_rng(SEED)
        def sample():
            for _ in range(NREP//100):
                yield b[rng.integers(g,size=(100,g))].sum(axis=1)
        u=np.vstack(list(sample())).T
        for key,num,den in [('le1024_n',1,0),('le1024_work',2,3),('gt8192_n',4,0),('gt8192_work',5,3)]:
            B=u[num]/u[den]
            leave=(b[:,num].sum()-b[:,num])/(b[:,den].sum()-b[:,den])
            frac=b[:,num]/b[:,den]
            groups.append(dict(group=name,cluster=level,clusters=g,metric=key,
                       value=b[:,num].sum()/b[:,den].sum(),equal_avg=frac.mean(),equal_median=np.median(frac),
                       boot025=np.quantile(B,.025),boot975=np.quantile(B,.975),
                       drop_one_min=leave.min(),drop_one_max=leave.max(),replicates=NREP))

def main():
    f,out=map(Path,sys.argv[1:3])
    out.mkdir(exist_ok=True,parents=True)
    d=read(f)
    # Preserve the release counts. Check duplicate trace_keys separately.
    assert d.duplicated('key').sum()==d.duplicated(['key','L','A','H','O','model','event','sess','i','user']).sum()==514
    print('raw counts',len(d),d.A.eq(0).sum(),d.event.isna().sum(),d.groupby('provider').size().to_dict())
    pos=d[d.A>0]
    tool=pos[pos.event=='tool_result']
    user=pos[pos.event=='user_message']
    dedup=d.drop_duplicates('key').sort_values(['provider','user','sess','i']).copy()
    assert not dedup.duplicated(['provider','user','sess','i']).any()
    lag=dedup.groupby(['provider','user','sess'])[['L','O','model','i']].shift()
    x=dedup[(dedup.event=='tool_result')&(dedup.A>0)&(lag.L>0)&
            (lag.i==dedup.i-1)&(lag.model==dedup.model)].copy()
    # This is a length difference, not a token prefix measurement.
    lag=lag.loc[x.index]
    x['growth']=(x.L-lag.L-lag.O).clip(lower=0).astype(np.int64)
    x['non_growth']=x.A-x[['A','growth']].min(axis=1)
    x['non_growth_even_no_output']=(x.A-(x.L-lag.L).clip(lower=0)).clip(lower=0)
    assert (x.non_growth>=0).all()
    rows=[];grid=[];groups=[]
    for name,v in [('all_pos',pos),('tool',tool),('user',user),('tool_claude',tool[tool.provider=='claude']),
                   ('tool_codex',tool[tool.provider=='codex']),('tool_hit95',tool[tool.H/tool.L>=.95]),
                   ('tool_context262k',tool[tool.L+tool.O<=262144]),('tool_context40_128k',tool[tool.L.between(40000,128000)]),
                   ('tool_dedup',(dedup[(dedup.event=='tool_result')&(dedup.A>0)])),('consecutive',x)]:
        tab(name,v,rows,grid,groups)
    growth=[]
    for name,v in [('all',x),('codex',x[x.provider=='codex']),('claude',x[x.provider=='claude']),
                   ('ctx262k',x[x.L+x.O<=262144])]:
        for key,q in [('all',v),('large',v[v.A>8192]),('small',v[v.A<=1024]),('growth_gt8192',v[v.growth>8192])]:
            growth.append(dict(group=name,part=key,n=len(q),A=q.A.sum(),growth=q.growth.sum(),
                          growth_gt_A_n=(q.growth>q.A).sum(),median_growth=q.growth.median(),
                          median_A=q.A.median(),mass=q.A.sum()/v.A.sum(),gt8192_n=(q.growth>8192).sum(),
                          gt8192_A=q.A[q.growth>8192].sum(),non_growth=q.non_growth.sum()/q.A.sum(),
                          non_growth_even_no_output=q.non_growth_even_no_output.sum()/q.A.sum()))
    for r,name in [(rows,'external_groups'),(grid,'external_curve'),(groups,'external_resample'),(growth,'external_growth')]:
        write(r,out,name)
    print(pd.DataFrame(rows)[['group','n','median_append','gt8192_n','gt8192_mass']].round(4).to_string(index=False))
    print(pd.DataFrame(growth).head(4).to_string(index=False))

if __name__=='__main__':main()
