"""Summary statistics for the block replay. No latency or model-specific bytes inferred.
Inputs: scratch/chain.parquet, scratch/model.parquet from free_chain.py.
"""
from pathlib import Path
import sys,json,gc
import pandas as pd
import numpy as np
import pyarrow.parquet as pq
from audit import write
from free_chain import CUTS

SEED=6122026
REPS=2400
def read(file):
    types=['model','kind','change','harness']
    cols=('session seg week j W roles out best adj new n complete primary exact_extension gap grid grid_extra optimistic opt_extra last'.split()
            +types+['extra'+str(k) for k in CUTS])
    x=pq.read_table(file,columns=cols,use_threads=False).to_pandas(categories=types,use_threads=False)
    for key in x.select_dtypes(include=np.integer):
        if x[key].max()<2**31:x[key]=x[key].astype('int32')
    assert (x.W-x.best==x.new).all() and (x.best>=x.adj).all() and (x.roles-x.W).between(0,15).all()
    x['max_w']=x.groupby('seg',sort=False).W.transform('max')
    x['max_gap']=x.groupby('seg',sort=False).gap.transform('max')
    x['all_append']=x.groupby('seg',sort=False).exact_extension.transform('sum')==x.n-1
    x['all_tool']=((x.kind=='tool')|(x.j==0)).groupby(x.seg).transform('min')
    return x

def groups(x,relax=False):
    base=x.primary & (x.n>1)
    cap=base&(x.max_w<=262144)
    yield 'all',base
    yield 'cap256',cap
    yield 'cap128',base&(x.max_w<=131072)
    yield 'no_eval',base&(x.harness!='eval:swe-bench')
    yield 'no_eval_cap256',cap&(x.harness!='eval:swe-bench')
    yield 'first12',base&(x.week<=12)
    yield 'last4',base&(x.week>12)
    yield 'first12_no_eval_cap256',cap&(x.harness!='eval:swe-bench')&(x.week<=12)
    yield 'last4_no_eval_cap256',cap&(x.harness!='eval:swe-bench')&(x.week>12)
    yield 'whole_session',base&x.complete
    yield 'append_only',base&x.all_append
    yield 'tool_only',base&x.all_tool
    yield 'short_gap',base&(x.max_gap<=30000)
    yield 'within_15min',base&(x.max_gap<=900000)
    yield 'long_chain',base&(x.n>=101)
    yield 'subsessions',~x.primary&(x.n>1)
    if relax:return
    for key in ['harness','model','week']:
        for f,c in x.loc[base,key].value_counts().sort_index().items():
            if c>=2000 or key=='week':yield key+'_'+str(f),base&(x[key]==f)

def tot(a):
    return int(np.sum(a,dtype=np.int64))
def ratio(a,b):
    return a/b if b else np.nan

def trace(x,tag,groupset,stats,curves):
    for name,mask in groupset:
        s=mask & (x.j>0);idx=np.flatnonzero(s)
        if not idx.size:continue
        def a(key):return x[key].values[idx]
        j=a('j');n=a('n');w=a('new');L=a('W');v=a('out')
        e=tot(w);r=tot(v);b=tot(a('best'));obs=len(idx)
        first=mask&(x.j==0)
        num=int(first.sum())
        c=a('change')=='mutation';big=w>8192
        result=dict(dataset=tag,group=name,segments=num,sessions=x.session[s].nunique(),
                    n=obs,first_W=int(x.W[first].sum()),first_out=int(x.out[first].sum()),out=r,W=tot(L),
                    extension=tot(a('exact_extension')),unchanged=tot(w==0),
                    old_win=tot(a('best')>a('adj')),old_gain=tot(a('best')-a('adj')),work=e,
                    mutations=tot(c),mutation_work=tot(w[c]),gt8192=tot(big),gt8192_work=tot(w[big]),
                    tool=tot(a('kind')=='tool'),maxgap=int(a('gap').max()),
                    p50=np.quantile(w,.5),p90=np.quantile(w,.9),p99=np.quantile(w,.99),p999=np.quantile(w,.999),
                    memory=b)
        stats.append(result)
        # Groups are unions of full segments including all eligible post-entry requests.
        for key in list(CUTS)+['grid','opt']:
            if key in ('grid','opt'):
                z=a('grid' if key=='grid' else 'optimistic')
                add=a(key+'_extra');k=2048
            else:z=w;add=a('extra'+str(key));k=key
            hit=z<=k;pos=z>0;delta=tot(z[hit]);cost=tot(z);extra=tot(add);net=delta-extra
            shifted=tot(w[hit])
            if key not in ('opt','grid'):assert 0<=net<=delta and not add[hit].any()
            assert not add[hit].any()
            med=add[add>0]
            # optimistic co-located output proxy only changes D's service. P still faces raw input.
            baseline=e if key=='opt' else cost
            pwork=baseline-shifted+extra if key=='opt' else baseline-net
            curves.append(dict(dataset=tag,group=name,kind=key if isinstance(key,str) else 'block',limit=k,
                 n=obs,segments=num,total_work=baseline,selected=tot(hit),positive_selected=tot(hit&pos),
                 select_fraction=hit.mean(),out_shift=tot(v[hit]),baseline_shift=(shifted if key=='opt' else delta),
                 work=delta,work_fraction=ratio(delta,baseline),extra=extra,repeat_fraction=ratio(extra,delta),
                 p=pwork,p_reduction_fraction=ratio(baseline-pwork,baseline),net=baseline-pwork,
                 additional=pwork+delta-baseline,recoveries=len(med),max_extra=int(max(med,default=0)),
                 p90_extra=np.quantile(med,.90) if len(med)>0 else 0,
                 p99_extra=np.quantile(med,.99) if len(med)>0 else 0,
                 logical_prefix_share=ratio(tot(a('best')[hit]),b),short_end=tot(a('last')[hit]),
                 next_mutation_extra=tot(add[c])))
    print(tag,len(stats),len(curves),flush=True)

def bootstrap(x,name,mask,blocks,rng):
    # Cluster stability of these published sessions. No claim of independent provider/account dynamics.
    # Chunked cluster draw limits memory, sessions are never split across weeks.
    index=np.flatnonzero(mask & (x.j>0))
    w=x.new.values[index]
    arr=[np.ones_like(w),w]
    specs=[]
    for k in (512,2048):
        flag=w<=k;add=x['extra'+str(k)].values[index];raw=flag*w
        offset=len(arr);arr.extend([flag,raw,add,raw-add])
        specs.extend([(k,'fraction',offset,0),(k,'d_share',offset+1,1),
                      (k,'repeated',offset+2,offset+1),(k,'p_relief',offset+3,1)])
    for base in ['week','session']:
        u,ic=np.unique(x[base].values[index],return_inverse=True)
        if len(u)<5:continue
        mat=np.vstack([np.bincount(ic,weights=v) for v in arr])
        agg=mat.sum(axis=1);drop=agg[:,None]-mat
        # Resample all units within a cluster, reporting both ratio of sums and leave-one-out.
        draw=np.empty((REPS,len(arr)),dtype=float)
        for n in range(0,REPS,40):
            ids=rng.integers(0,len(u),size=(min(40,REPS-n),len(u)))
            for h,v in enumerate(mat):draw[n:n+len(ids),h]=v[ids].sum(axis=1)
        for k,f,a,b in specs:
            val=draw[:,a]/draw[:,b];one=drop[a]/drop[b]
            blocks.append(dict(group=name,cluster=base,count=len(u),limit=k,metric=f,reps=REPS,seed=SEED,
                   measure=agg[a]/agg[b],lo=np.quantile(val,.025),hi=np.quantile(val,.975),
                   drop_min=one.min(),drop_max=one.max(),within_group_mean=(mat[a][mat[b]>0]/mat[b][mat[b]>0]).mean()))

def detail(x):
    q=x.primary&(x.j>0)
    tmp=[]
    for name,r in [('append',x.change=='append'),('mutation',x.change=='mutation'),
                   ('old',x.best>x.adj),('only_previous',x.best==x.adj),('tool',x.kind=='tool'),
                   ('user',x.kind=='user'),('positive_growth',x.W>x.groupby('seg').W.shift()),
                   ('last',x['last']),('nonlast',~x['last']),('le2s',x.gap<=2000),('gt2s',x.gap>2000),
                   ('gt15m',x.gap>900000),('all',x.j>0)]:
        z=q&r
        w=x.new[z].to_numpy();res=x.roles[z].to_numpy()-x.W[z].to_numpy()
        assert 0<=res.min()<=res.max()<=15
        item=dict(group=name,n=len(w),total=tot(w),raw=tot(x.W[z].to_numpy()),
              gain=tot((x.best[z]-x.adj[z]).to_numpy()),heavy_n=tot(w>8192),heavy_tokens=tot(w[w>8192]),
              lo_work=tot(np.maximum(0,w+res-15)),hi_work=tot(w+res))
        for k in (512,2048):
            item['le'+str(k)]=tot(w<=k)
            item['certain'+str(k)]=tot(w+res<=k)
            item['possible'+str(k)]=tot(w+res-15<=k)
            item['work'+str(k)]=tot(w[w<=k])
            item['extra_on_these'+str(k)]=tot(x['extra'+str(k)][z].to_numpy())
        tmp.append(item)
    return tmp

def main():
    cache,out=map(Path,sys.argv[1:3])
    stats=[];curves=[];tests=[];boot=[];rng=np.random.default_rng(SEED)
    for strict in (True,False):
        tag='chain' if strict else 'model'
        path=cache/(tag+'.parquet')
        d=json.loads(path.with_suffix('.counts').read_bytes())
        assert d['root']==12002 and d['root_req']==1186582 and d['sessions']==14036
        assert d['requests']==1222199 and d['tested_pairs']>50000
        tests.append(dict(dataset=tag,**d))
        x=read(path)
        assert len(x)==d['valid'] and x.seg.nunique()==d['segments']
        trace(x,tag,groups(x,not strict),stats,curves)
        if strict:
            for name,mask in groups(x,False):
                if name in ['all','no_eval_cap256','cap256','last4','first12']:bootstrap(x,name,mask,boot,rng)
            write(detail(x),out,'free_detail')
        del x
        gc.collect()
    write(stats,out,'free_groups')
    write(curves,out,'free_curve')
    write(tests,out,'free_tests')
    write(boot,out,'free_bootstrap')
    print(pd.DataFrame(curves).query("dataset=='chain' and group=='all'")[['limit','kind','selected','work','extra','repeat_fraction','p_reduction_fraction']].to_string(index=False))
if __name__=='__main__':main()