"""Validate independent A100 data and locate leading/trailing differences.
Usage: python -B pds_audit.py WORK OUT [MANIFEST_DIR]
Never run the external launch scripts. See pds_files.csv for source JSONs.
"""
from pathlib import Path
import hashlib,heapq,json,sys
import numpy as np,pandas as pd
from audit import write
def main(work,out,metadata=None):
    manifest=pd.read_csv((metadata or out)/'pds_files.csv')
    tables=[];details=[];split=[]
    assert len(manifest)==manifest.url.nunique()==279
    for row in manifest.itertuples():
        *_,site,name=row.url.split('/')
        tag=name.removesuffix('_'+site+'.json')
        raw=(work/'pds'/name).read_bytes()
        assert len(raw)==row.bytes and hashlib.sha256(raw).hexdigest()==row.sha256
        x=json.loads(raw)
        n=x['completed'];duration=x['duration'];cc=x['max_concurrency']
        assert x['failed']==0 and n==x['num_prompts'] and x['model_id']=='Qwen/Qwen3-8B'
        y=x['total_output_tokens'];w=x['total_input_tokens']
        assert abs(x['output_throughput']-y/duration)<1e-8
        lag=np.array(x['queue_times']);lat=np.array(x['latencies'])
        assert len(lat)==len(lag)==n and np.min(lag)>=0 and np.min(lat)>0
        assert abs(1000*lat.mean()-x['mean_ttft_ms']-(y/n-1)*x['mean_tpot_ms'])<.01
        info=dict(tag=tag,site=site,cc=cc,n=n,tok_in=w,tok_out=y,time=duration,
               tps=y/duration,ttft_ms=x['mean_ttft_ms'],p99_ttft_ms=x['p99_ttft_ms'],
               tpot_ms=x['mean_tpot_ms'],p99_itl_ms=x['p99_itl_ms'],mean_latency=lat.mean(),max_latency=lat.max(),
               when=x['date'],avg_inflight=sum(lat)/duration)
        if cc:
            # Verify timing with a second reconstruction using latencies ONLY.
            # At each completion the next request takes the first free client slot.
            queue=[0.]*cc;f=[]
            for v in lat:
                end=heapq.heappop(queue)+v
                f.append(end);heapq.heappush(queue,end)
            u=lag+lat
            info.update(tail_error_ms=1000*(duration-max(u)),slot_error_ms=1000*max(abs(u-f)),
                        refill_error_ms=1000*max(abs(np.sort(u)[:-cc]-lag[cc:])))
            if tag.startswith('enterprise_rag'):
                assert w==8192*n and y==128*n
                for i in range(n):
                    details.append(dict(site=site,cc=cc,position=i+1,t=lag[i],lat=lat[i],finish=u[i],independent=f[i]))
                if cc not in (1,8):
                    cut=n-16
                    span=np.max(u[:cut])
                    split.append(dict(site=site,cc=cc,head_count=cut,time=duration,head_end=span,
                        remain=duration-span,tail_min=np.min(u[cut:]),tail_med_gap=np.median(np.diff(np.sort(u[cut:]))),
                        gap_min=np.min(u[cut:])-span,head_mean=np.mean(lat[:cut]),tail_mean=np.mean(lat[cut:]),
                        head_max=np.max(lat[:cut]),tail_min_latency=np.min(lat[cut:]),tail_max=np.max(lat[cut:]),
                        head_end_slots=max(f[:cut]),remain_slots=max(f)-max(f[:cut])))
        tables.append(info)
    g=pd.DataFrame(tables)
    for field in ('n','tok_in','tok_out'):
        assert g.groupby('tag')[field].nunique().max()==1
    assert len(g.groupby('tag'))==31 and g.groupby('tag').site.nunique().min()==9
    print(g[['tail_error_ms','slot_error_ms','refill_error_ms']].agg(['count','min','max']))
    h=g[g.cc.notna()&~g.tag.isin(['decode_under_burst','injected_burst'])]
    p=h.pivot(index='tag',columns='site',values='tps')
    print(p.idxmax(axis=1).value_counts())
    assert len(p)==19
    m=pd.DataFrame(split)
    print(m[m.site.isin(['collocated_2x_tp2','disagg_2p2d'])].T)
    write(g.sort_values(['tag','site']),out,'pds_runs')
    write(details,out,'pds_rag')
    write(m,out,'pds_break')
if __name__=='__main__':main(*map(Path,sys.argv[1:]))
