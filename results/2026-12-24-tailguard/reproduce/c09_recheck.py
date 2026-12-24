"""Read-only matched reanalysis of the older 8-card Qwen3.5 C09 archive.
Unit of the algebra is a fixed client chain, not a request assumed independent.
Never combine these rates or counts with the 6-card TCP pilot.
"""
import sys,json
from pathlib import Path
from itertools import chain
import pandas as pd
import numpy as np
from audit import write,rows,sha,STATE,ATT
def analyze(root):
    e=root/'experiments';w=root/'workload'
    manifest=json.loads((root/'manifest.json').read_bytes())
    pp=json.loads((w/'plan.json').read_bytes())
    files=[w/'requests.jsonl.gz',w/'plan.json',e/'deployment.json']
    q=pd.DataFrame(rows(w/'requests.jsonl.gz'))[['id','session_id','turn','prompt_tokens','tool_gap_s']].set_index('id')
    assert len(q)==8064 and q.index.is_unique and (q.tool_gap_s==0).all() and q.groupby('session_id').size().eq(84).all()
    data={}
    for exp in ['native','whole-suffix-choice','position-credit']:
        doc=e/(exp+'.json');rq=e/(exp+'-requests.jsonl.gz')
        files.extend([doc,rq]);meta=json.loads(doc.read_bytes())
        assert meta['input_sha256']==pp['workload_sha256']
        v={d['id']:d['arms'] for d in rows(rq)}
        assert set(q.index)==set(v)
        for key,record in meta['arms'].items():
            a=pd.DataFrame.from_dict({i:a[key] for i,a in v.items()},orient='index')
            assert a.index.is_unique
            x=q.join(a).sort_values(['session_id','turn'])
            raw=record['service']
            assert x.expected_prompt_tokens.eq(x.prompt_tokens).all() and x.completion_tokens.eq(2).all()
            assert x.finish_reason.eq('stop').all() and raw['success']==len(x)
            assert raw['correct']==x.label_correct.sum()
            x['local']=x.route=='local'
            x['ttft']=x.first_s-x.ready_s
            x['duration']=x.end_s-x.ready_s
            x['tail']=x.end_s-x.first_s
            x['gap']=x.ready_s-x.groupby('session_id').end_s.shift(1).fillna(0)
            x['root']=np.where(x.turn==0,x.ready_s,0)
            x['wire']=x.descriptor_bytes/1e6
            x['defer']=x.get('D_local_admission_to_first_dispatch_ms',pd.Series(np.nan,index=x.index))/1000
            x['passes']=x.get('D_local_prioritized_schedule_passes',pd.Series(np.nan,index=x.index))
            x['dispatch']=x.get('P_HTTP_send_to_first_dispatch_ms',np.nan)/1000
            x['forward']=x.get('P_first_dispatch_to_retain_ms',np.nan)/1000
            x['kv']=x.get('alloc_to_ready_ms',np.nan)/1000
            x['in_queue']=x.get('last_rank_queue_ms',np.nan)/1000
            x['transfer']=x.get('submit_to_end_ms',np.nan)/1000
            x['residual']=x.ttft-(x.dispatch+x.forward+x.kv)
            assert x.duration.gt(0).all() and x.gap.min()>-1e-8
            assert x.loc[~x.local,'descriptor_bytes'].eq(STATE+x.loc[~x.local,'pages']*2*ATT).all()
            assert x.loc[x.local,'descriptor_bytes'].eq(0).all()
            assert abs(x.ttft.mean()-raw['TTFT_from_ready_s']['mean'])<1e-6
            assert abs(x.end_s.max()-raw['drained_s'])<1e-6
            assert abs(2*len(x)/x.end_s.max()-raw['output_tokens_s'])<1e-6
            data[key]=x
    sources=[]
    for path in files:
        name=path.relative_to(root).as_posix();h=sha(path)
        assert manifest['files'][name]['sha256']==h
        sources.append(dict(path='results/2026-12-03-swe-c09/'+name,sha256=h))
    return data,sources
def metrics(q):
    final=q.groupby('session_id').end_s.max()
    d=final.max()
    assert abs(q.duration.sum()/96+q.gap.sum()/96-final.mean())<1e-7
    return dict(n=len(q),elapsed_s=d,out=len(q)*2,tps=len(q)*2/d,local=q.local.sum(),
        wire_GB=q.wire.sum()/1000,ttft=q.ttft.mean(),p90=q.ttft.quantile(.9),p95=q.ttft.quantile(.95),p99=q.ttft.quantile(.99),
        correct=q.label_correct.sum(),merit=q.label_correct.sum()/d,
        root_s=q.root.sum()/96,release_s=(q.gap.sum()-q.root.sum())/96,mean_duration_s=q.duration.sum()/96,finish=final.mean(),
        first_done=final.min(),median_done=final.median(),p90_done=final.quantile(.9),drain=d-final.mean(),last=final.idxmax())
def one(base,ref,label,sel):
    q=base[sel];w=ref[sel]
    assert q.index.equals(w.index) and len(w)>0
    out=dict(group=label,n=len(w),local=w.local.sum(),D_changes=w.D.ne(q.D).sum(),base_correct=q.label_correct.sum(),
            choice_correct=w.label_correct.sum(),labels_changed=(q.answer_label!=w.answer_label).sum(),outputs_changed=(q.raw_answer_sha256!=w.raw_answer_sha256).sum(),
            faster=(w.ttft<q.ttft).sum(),p95base=q.ttft.quantile(.95),p95new=w.ttft.quantile(.95),
            p99base=q.ttft.quantile(.99),p99new=w.ttft.quantile(.99),m50diff=(w.ttft-q.ttft).median(),
            sum_per_chain=(w.duration-q.duration).sum()/96,
            queue_total=w.defer.sum(),TTFT_total=w.ttft.sum(),minutes=w.duration.sum()/60)
    for col in 'duration ttft tail wire kv in_queue transfer defer passes dispatch forward residual'.split():
        u,v=q[col],w[col]
        out[col+'_base']=u.mean();out[col+'_new']=v.mean()
        out[col+'_diff']=(v-u).mean()
    return out

def main():
    root,out=map(Path,sys.argv[1:3])
    data,src=analyze(root)
    write(src,out,'c09_files')
    rate=[];by={};pairs=[];tail=[];clients=[];queues=[];deadline=[];phase=[]
    for n,x in data.items():
        a=metrics(x)
        rate.append(dict(arm=n,**a));by[n]=a
    write(rate,out,'c09_rates')
    for name,ref in data.items():
        if name.startswith('round') or name.startswith('qual'):continue
        low=name.endswith('12p5')
        ids=['round-1-12p5','round-4-12p5'] if low else ['round-2-25','round-3-25']
        eligible=ref.eligible_for_local.astype(bool)
        local=ref.local
        y=ref.loc[local]
        for tag,m in [('all',np.ones(len(y),bool)),('D0',y.D.eq('D0')),('D1',y.D.eq('D1'))]:
            z=y[m]
            queues.append(dict(arm=name,route=tag,n=len(z),min_prompt=z.prompt_tokens.min(),max_prompt=z.prompt_tokens.max(),
                n_hot=(z.local_route_seed==False).sum(),mean=z.ttft.mean(),p95=z.ttft.quantile(.95),p99=z.ttft.quantile(.99),
                delay_mean=z.defer.mean(),delay95=z.defer.quantile(.95),delay_share=z.defer.sum()/z.ttft.sum(),
                corr=z.defer.corr(z.ttft,method='spearman'),tail_count=(z.ttft>ref.ttft.quantile(.95)).sum(),
                tail_corr=z.passes.corr(z.ttft,method='spearman') if z.passes.notna().any() else np.nan))
        for pc in [.5,.75,.9,.95,.99,.999]:
            ctr=ref.ttft.quantile(pc);sel=ref.ttft>=ctr
            tail.append(dict(arm=name,pc=pc,ttft=ctr,n=sel.sum(),local=(sel&local).sum(),local_pct=(sel&local).sum()/sel.sum(),
                             share_wait=ref[sel&local].defer.sum()/ref[sel&local].ttft.sum() if (sel&local).any() else np.nan))
        for source in ids:
            b=data[source]
            assert b.index.equals(ref.index) and np.allclose(b.root,ref.root)
            groups=[('all',local|~local),('local',local),('remote',~local),('eligible',eligible),('ineligible',~eligible),
                ('sameD_local',local&ref.D.eq(b.D)),('sameD_remote',(~local)&ref.D.eq(b.D)),('same_remote_B',(~local)&ref.descriptor_bytes.eq(b.descriptor_bytes))]
            for label,select in groups:
                if select.any():pairs.append(dict(base=source,test=name,**one(b,ref,label,select)))
            for phaseid in range(7):
                for rtag,mask in [('local',local),('remote',~local)]:
                    flag=mask&(ref.turn//12==phaseid)
                    if not flag.any():continue
                    phase.append(dict(base=source,test=name,path=rtag,period=phaseid,n=flag.sum(),
                                diff=(ref[flag].ttft-b[flag].ttft).mean(),cost=(ref[flag].duration-b[flag].duration).sum()/96))
            w=pd.DataFrame({'session':ref.session_id,'new':ref.end_s,'old':b.end_s,'short':local.astype(int),
                'paid':(ref.duration-b.duration).where(local,0),'rest':(ref.duration-b.duration).where(~local,0),
                'gaps':ref.gap-b.gap,'tail':ref.ttft>=ref.ttft.quantile(.95)})
            session=w.groupby('session').agg(dict(new='max',old='max',short='sum',paid='sum',rest='sum',gaps='sum',tail='sum'))
            assert np.allclose(session.new-session.old,session.paid+session.rest+session.gaps,atol=1e-7)
            for row in session.reset_index().to_dict('records'):clients.append(dict(test=name,base=source,**row))
            for u in [.75,1,1.25,1.5,1.75,2,2.25,2.5,3,4,5,7,b.ttft.quantile(.95)]:
                a=(ref.ttft<=u);c=(b.ttft<=u)
                deadline.append(dict(base=source,test=name,limit=u,base_hit=c.mean(),new_hit=a.mean(),timely_change=a.sum()-c.sum(),
                    local_change=a[local].sum()-c[local].sum(),remote_change=a[~local].sum()-c[~local].sum(),
                    reference=abs(u-b.ttft.quantile(.95))<1e-6,base_correct=(c&b.label_correct).sum(),
                    new_correct=(a&ref.label_correct).sum()))
    for v,s in [(pairs,'pairs'),(tail,'tail'),(clients,'clients'),(queues,'queues'),(deadline,'deadline'),(phase,'periods')]:
        write(v,out,'c09_'+s)
    print(pd.DataFrame(rate)[['arm','elapsed_s','out','tps','ttft','p90','p95','p99','finish','drain']].round(4).to_string(index=False))
    tab=pd.DataFrame(pairs)
    print(tab.query('group in ["local","remote"]')[['base','test','group','n','faster','labels_changed','ttft_base','ttft_new','kv_diff','dispatch_diff','forward_diff','defer_new','sum_per_chain']].round(4).to_string(index=False))
if __name__=='__main__':main()