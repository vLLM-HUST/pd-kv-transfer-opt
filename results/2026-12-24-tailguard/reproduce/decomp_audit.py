"""Read DecompBench's 150 public experiments. No upstream executable code.
Source: J. Yang et al., IPCCC 2026, 6954437. See decomp_files.csv and chapter 21.
All values in seconds except *_ms. The first timestamp refers to a parsed event.
"""
import sys,json,hashlib,math
from pathlib import Path
from collections import Counter
import numpy as np
import pandas as pd
from audit import write
WORK={'long_context_32k':'32K','long_output':'out','short_chat':'chat'}

def pct(q,x):
    s=np.sort(q.dropna().to_numpy())
    return s[round((len(s)-1)*x)] if len(s) else np.nan

def close(a,b):
    return (pd.isna(a) and pd.isna(b)) or np.isclose(float(a),float(b),rtol=1e-8,atol=1e-7)

def read_one(src,ref):
    f=src/Path(ref.result_path).name
    x=json.loads(f.read_bytes())
    assert x['model_revision']=='b968826d9c46dd6066d109eabc6255188de91218' and x['model']=='Qwen/Qwen3-8B'
    assert x['gpu']=='A100-40GB:4' and x['radix_cache']=='enabled'
    cfg=x['serving_config']
    assert cfg['runtime_package_versions']['sglang']=='0.5.14'
    assert cfg['nccl_env']['NCCL_P2P_DISABLE']=='1'
    assert cfg['runtime_package_versions']['mooncake-transfer-engine']=='0.3.11.post1'
    assert {rec['gpu_name'] for rec in x['gpu_samples']}=={'NVIDIA A100-SXM4-40GB'}
    assert cfg['sglang_extra_server_args']=='--disable-cuda-graph --disable-custom-all-reduce --enable-metrics'
    assert x['warmup_sec']==120 and x['duration_sec']==300 and x['stable_window_sec']==180
    assert x['experiment']['replicate']==ref.replicate
    assert x['workload']==ref.workload and x['architecture']==ref.architecture and x['rate_rps']==ref.rate_rps
    assert ref.requests==x['requests']==len(x['selected_cases'])==len(x['results'])
    q=pd.DataFrame(x['results'])
    sel=pd.DataFrame(x['selected_cases'])
    for k in ('request_id','source_id','pool_index','source_dataset'):assert (q[k]==sel[k]).all()
    assert (q.input_tokens_expected==sel.input_tokens).all()
    assert not q.pool_index.duplicated().any() and not q.request_id.duplicated().any()
    assert (q.arrival_s==q.scheduled_offset_s).all() and abs(q.arrival_s-np.arange(len(q))/ref.rate_rps).max()<1e-8
    assert abs(q.request_start_offset_s-q.arrival_s-q.arrival_delay_s).max()<1e-7
    assert q.arrival_s.iloc[0]==0
    k=q.ok
    assert k.sum()==ref.ok and (~k).sum()==ref.failed
    assert (q.prompt_tokens[k]==q.input_tokens_expected[k]).all()
    assert q.loc[k,['ttft_s','e2e_s','completion_tokens']].notna().all().all()
    assert (q.completion_tokens[k]<=sel.max_tokens[k]).all()
    assert (q.completion_tokens[k]>=2).all()
    # Both timestamps in stream_generate are measured inside run_one_request.
    # Bracket first parsed event, without assuming unobserved call overhead is zero.
    t=pd.DataFrame(dict(pos=np.arange(len(q)),ok=k,plan=q.scheduled_offset_s,start=q.request_start_offset_s,
                        input=q.input_tokens_expected,cap=sel.max_tokens,finish=q.completed_offset_s,
                        chars=q.output_chars.where(k,0).astype(int) if 'output_chars' in q else np.zeros(len(q),int),
                        out=q.completion_tokens.where(k,0).astype(int),tt=q.ttft_s.where(k),e=q.e2e_s.where(k)))
    t['post']=t.e-t.tt
    t['first_lo']=t.start+t.tt
    t['first_hi']=t.finish-t.post
    t['avg_ms']=1e3*t.post/(t.out-1)
    assert (t.first_lo[k]<=t.first_hi[k]).all()
    assert np.all((t.finish>=t.start)&(t.start>=t.plan-1e-5))
    assert sum(t.out)==ref.completion_tokens and np.isclose(sum(t.out)/max(t.finish),ref.output_tokens_per_s)
    # Store one non-text, non-identifying digest per whole plan and one per length vector.
    info=[[v['request_id'],v['source_id'],v['pool_index'],v['input_tokens'],v['max_tokens'],r['scheduled_offset_s']]
          for v,r in zip(x['selected_cases'],x['results'])]
    plan=hashlib.sha256(json.dumps(info,separators=(',',':')).encode()).hexdigest()
    logs=dict(file=f.name,arch=ref.architecture[0].upper(),work=WORK[ref.workload],rps=ref.rate_rps,
        replicate=ref.replicate,plan=plan,applied_seed=x['experiment']['pool_seed'],
        official_pass=int(x['summary']['pass']),stable=int(x['summary']['stable']),
        cache_rate_max=ref.cache_hit_rate_max,queue_max=ref.server_queue_max,model_sha=x['model_revision'],
        workload_sha=x['workload_file_sha256'],package=cfg['runtime_package_versions']['sglang'],
        gpu_samples=len(x['gpu_samples']),server_samples=len(x['server_metric_samples']))
    if ref.workload=='long_context_32k':
        assert (sel.source_dataset=='zai-org/LongAlign-10k').all()
        t['case_index']=sel.pool_index
        t['case_key']=[hashlib.sha256(json.dumps(v[:-1],separators=(',',':')).encode()).hexdigest() for v in info]
    return t,logs

def main(src,out):
    c=pd.read_csv(src/'condition_results.csv')
    assert len(c)==c.result_path.nunique()==150 and len(list(src.glob('*.json')))==150
    results=[];rows=[]
    for ix,ref in enumerate(c.itertuples()):
        t,rec=read_one(src,ref)
        for name,start in [('all',0),('stable',120)]:
            d=t[t.plan>=start]
            s=d[d.ok]
            n=len(d)
            duration=d.finish.max()-start
            on_time=0
            T,E={'32K':(15,60),'out':(3,60),'chat':(2,10)}[rec['work']]
            on_time=((s.tt<=T)&(s.e<=E)).sum()
            if start:
                assert n==round(180*ref.rate_rps) and (ref.failed>0 or n==len(s))
                assert close(pct(s.tt,.95),ref.ttft_p95_s) and close(pct(s.e,.95),ref.e2e_p95_s)
                assert close(s.out.sum(),ref.stable_completion_tokens) and close(s.out.sum()/180,ref.stable_output_tokens_per_s)
                assert close(on_time,ref.stable_good_requests)
            md=dict(**rec,cohort=name,n=n,ok=len(s),failed=n-len(s),inp=d.input.sum(),input_min=d.input.min(),
                  input_max=d.input.max(),output=s.out.sum(),stop_short=sum(s.out<s.cap),duration=duration,
                  tps=s.out.sum()/duration,within_target=on_time,first_submit_s=d.start.iloc[0]-start,
                  last_submit_s=d.start.iloc[-1]-start,last_pos=int(d.finish.idxmax()),
                  residual_max_ms=(s.first_hi-s.first_lo).max()*1e3,output_sha256=hashlib.sha256(d.out.to_numpy('<i8').tobytes()).hexdigest())
            for k in ['tt','post','avg_ms','e']:
                md[k+'_mean']=s[k].mean();md[k+'_95']=pct(s[k],.95)
            results.append(md)
        if rec['work']=='32K':
            for k in ['arch','work','rps','replicate']:t[k]=rec[k]
            rows.append(t)
    r=pd.DataFrame(results)
    assert (r.groupby(['cohort','work','rps','replicate']).plan.nunique()==1).all()
    assert (r.groupby(['cohort','work','rps','replicate']).arch.nunique()==5).all()
    print(r[r.cohort=='all'][['n','ok','failed','output','official_pass']].sum())
    print('unique output vectors per match',r[r.cohort=='all'].groupby(['work','rps','replicate']).output_sha256.nunique().groupby(level=0).value_counts())
    write(r,out,'decomp_runs')
    xx=pd.concat(rows,ignore_index=True)
    assert xx.groupby('case_index').case_key.nunique().max()==1
    # Deterministic local identifiers group equal input identities and caps. No source prompts or ID lists exported.
    xx['case']=pd.factorize(xx['case_key'],sort=True)[0]
    write(xx.drop(columns=['case_index','case_key']),out,'decomp_32k')
    g=r.groupby(['cohort','work','rps','arch'],as_index=False)
    tot=g.agg(trials=('replicate','size'),passed=('official_pass','sum'),requests=('n','sum'),ok=('ok','sum'),failed=('failed','sum'),
              output=('output','sum'),seconds=('duration','sum'),tt95=('tt_95','mean'),e95=('e_95','mean'),
              good=('within_target','sum'),mean_post=('post_mean','mean'),min_tps=('tps','min'),max_tps=('tps','max'))
    tot['tps']=tot.output/tot.seconds
    for base in ['A','C','D']:
        ref=tot[tot.arch==base].set_index(['cohort','work','rps']).tps
        tot['vs_'+base+'_pct']=100*(tot.tps/ref.reindex(pd.MultiIndex.from_frame(tot[['cohort','work','rps']])).to_numpy()-1)
    write(tot,out,'decomp_arm')
    print(tot[(tot.work=='32K') & (tot.rps==.4)].to_string(index=False))
if __name__=='__main__':main(*map(Path,sys.argv[1:3]))
