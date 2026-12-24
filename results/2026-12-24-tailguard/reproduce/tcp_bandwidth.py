"""Raw-event audit of Jun (2026), Chunk First, D2. CC BY 4.0 (see Chapter 20).
Run after public_tcp.py and tcp_more.py with the same SCRATCH and OUT directories.
Measurements are from an external machine. FIFO is a separate thought experiment.
All times here use seconds unless suffixed _ms. Row IDs are zero based.
"""
from pathlib import Path
import sys,tarfile,json,hashlib
import numpy as np
import pandas as pd
from audit import write
from tcp_series import read
UNIT=2240*65536
BWS=(5,3,2,1)
IPERF=(4.97,2.98,1.99,.995)
N=100
O=512

def load_fixed(src,out):
    data=pd.read_csv(out/'tcp_raw_runs_early.csv')
    q=data[(data.stage=='D') & (data.rate=='0.5') & (data.input_total==N*4096)].copy()
    cfg=list(q.config)
    assert cfg==['p1_base','p1_best']+['p1_tcfix_%dgbit'%h for h in BWS]
    assert (q.out==N*O).all() and (q.reported_chunk==2560).all() and q.model.nunique()==1
    rec={}
    # vLLM v0.30.0 serve, get_request. Exponential interval rescaled to a total of 200 s.
    plan=np.random.RandomState(0).gamma(1,1/.5,size=N).cumsum()
    plan*=200/plan[-1]
    for name,row in zip(('base','best',*BWS),q.itertuples()):
        v=read(src,row.run)
        assert (v['inlen']==4096).all() and (v['outlen']==O).all() and v['ok'].all()
        assert (np.diff(v['indptr'])==O-1).all()
        rel=v['start']/1e3
        tt=v['ttft']/1e3
        e=v['e2e']/1e3
        gap=v['gaps'].reshape(N,O-1)/1e3
        arrivals=np.column_stack([tt,tt[:,None]+np.cumsum(gap,axis=1)])
        assert abs(arrivals[:,-1]-e).max()<1e-7
        assert min(np.diff(rel))>0 and np.argmax(rel+e)==N-1
        assert abs(rel-plan+plan[0]).max()<.004
        rec[name]=dict(run=row.run,rel=rel,tt=tt,end=e,gap=gap,epochs=arrivals,
                       abs=rel[:,None]+arrivals,dur=row.duration,plan=plan)
    return rec

def fifo(r,p,credit=0):
    # Virtual finish for a work-conserving fluid server with burst p>credit.
    # Returns an optimistic clock (ignores prefill, D and all endpoint costs).
    p=float(p)
    assert p>credit>=0
    t=np.arange(len(r))*p
    z=np.maximum.accumulate(np.array(r)-t)+t+p-credit
    now=0.; oracle=[]
    for a in r:
        now=max(now,a)+p
        oracle.append(now-credit)
    assert np.allclose(z,oracle,atol=1e-10,rtol=0)
    return z

def get_stats(rec):
    rows=[];pairs=[];timing=[];ser=[]
    for tag,z in rec.items():
        ref=rec[5 if tag in BWS else 'base']
        tt=z['tt'];r=z['rel'];e=z['end'];gap=z['gap']
        plan=z['plan'];extra=z['dur']-max(r+e)
        assert abs(extra-plan[0])<.01
        delta=z['epochs']-ref['epochs']; absolute=z['abs']-ref['abs']
        md=gap.max(1)
        same=(r+e).max()
        through=O*N/z['dur'];slope=O*N/same
        # Candidate denominator from first planned release. This uses the reconstructed schedule.
        approx=z['dur']-plan[0]
        d=dict(run=z['run'],config=tag,iperf_gbps=IPERF[BWS.index(tag)] if tag in BWS else np.nan,
              n=N,out=N*O,duration_s=z['dur'],tps=through,delta_tps_pct=100*(ref['dur']/z['dur']-1),
              active_s=same,active_tps=slope,delta_active_pct=100*((ref['rel']+ref['end']).max()/same-1),
              first_planned_s=plan[0],plan_based_s=approx,plan_based_tps=N*O/approx,
              delta_plan_pct=100*((ref['dur']-plan[0])/approx-1),
              timer_residual_s=extra-plan[0],arrive_dev_ms=max(abs(r-plan+plan[0]))*1000,
              last_start_s=r[-1],last_ttft_s=tt[-1],last_stream_s=e[-1]-tt[-1],
              late_ttft=sum(tt>ref['tt']),late_end=sum(e>ref['end']),late_events=(delta>0).sum(),
              late_absolute=(absolute>0).sum(),mean_later_s=delta.mean(),min_later_s=delta.min(),
              min_absolute_s=absolute.min(),mean_later_ttft_s=delta[:,0].mean(),mean_later_end_s=delta[:,-1].mean(),
              chat=sum((tt<=1)&(md<=.05)),doc=sum((tt<=3)&(md<=.25)))
        for k,x in [('ttft_s',tt),('end_s',e),('tpot_ms',gap.mean(1)*1e3),('maxgap_ms',md*1e3)]:
            d[k+'_avg']=x.mean()
            for p in [50,90,99,100]:d[k+'_'+str(p)]=np.percentile(x,p)
        rows.append(d)
        for i in range(N):
            pairs.append(dict(config=tag,pos=i,arrival_s=r[i],plan_s=plan[i]-plan[0],ttft_s=tt[i],end_s=e[i],
                              tpot_ms=gap[i].mean()*1e3,max_gap_ms=md[i]*1e3,later_ttft_s=delta[i,0],
                              later_end_s=delta[i,-1],min_later_s=delta[i].min(),mean_later_s=delta[i].mean(),
                              late_events=(delta[i]>0).sum(),late_absolute=(absolute[i]>0).sum()))
        if tag not in BWS:continue
        for size in [UNIT,140000000,120000000]:
            p=size*8e-9/tag
            # Keep no credit in this proxy. The relay calculation separately grants 10 ms.
            ready=fifo(r,p)
            q=ready-r
            t0=0.;start=[]
            for i,a in enumerate(r):
                if a>=t0:begin=i
                start.append(begin)
                t0=max(a,t0)+p
                ser.append(dict(gbps=tag,bytes_assumed=size,pos=i,first_pos=begin,arrival_s=a,fifo_s=q[i],ttft_s=tt[i],
                           wait_before_s=q[i]-p,elapsed_s=tt[i]-q[i]))
            timing.append(dict(gbps=tag,bytes_assumed=size,requests=N,assumed_mean_gbps=size*N*8e-9/200,
                   alone_s=p,fifo_avg_s=q.mean(),fifo_p99_s=np.percentile(q,99),fifo_max_s=q.max(),
                   idle_before=sum(np.arange(N)==start),max_group_size=max(np.bincount(start)),
                   ttft_avg_s=tt.mean(),corr_fifo_ttft=np.corrcoef(q,tt)[0,1],mean_resid_s=(tt-q).mean(),
                   min_resid_s=(tt-q).min(),shorter=(tt<q).sum()))
    return pd.DataFrame(rows),pairs,timing,ser

def metadata(src,out,rec):
    todo={r['run'] for r in rec.values()}
    details=[]
    with tarfile.open(src/'D.tar.gz','r|gz') as tar:
        for ent in tar:
            parts=ent.name.split('/')
            if len(parts)!=3 or parts[0]!='D' or parts[-1]!='result.json' or parts[1] not in todo:continue
            assert ent.isfile() and ent.size<50000000
            raw=tar.extractfile(ent).read()
            result=json.loads(raw)
            m=result['meta'];v=result['bench'];k=parts[1]
            assert k==m['run_id'] and not m['discarded'] and int(m['seed'])==0
            assert v['num_prompts']==v['completed']==N and v['burstiness']==1 and v['request_rate']==.5
            assert m['prefix_caching']=='off' and int(m['chunk'])==2560 and m['model']==v['model_id']
            r=next(x for x in rec.values() if x['run']==k)
            starts=np.array(v['start_times'])
            assert np.allclose(r['rel'],starts-starts.min(),rtol=0,atol=1e-9)
            assert abs(r['dur']-v['duration'])<1e-6
            details.append(dict(run=k,model=m['model'],chunk=m['chunk'],seed=m['seed'],prefix=m['prefix_caching'],
                       burstiness=v['burstiness'],rps=v['request_rate'],sha256=hashlib.sha256(raw).hexdigest()))
            todo.remove(k)
    assert not todo
    write(pd.DataFrame(details).sort_values('run'),out,'tcp_bw_inputs')

def main(src,out):
    rec=load_fixed(src,out)
    metadata(src,out,rec)
    stats,per,clocks,flow=get_stats(rec)
    all_runs=pd.concat([pd.read_csv(out/('tcp_raw_runs'+s+'.csv')) for s in ['_early','']])
    assert len(all_runs)==all_runs.run.nunique()==313
    print(all_runs[['n','ok','errors','out','gaps','events_ne_outputs']].sum())
    assert stats.iloc[-1].late_events==stats.iloc[-1].late_absolute==N*O
    print(stats[['config','out','duration_s','tps','active_tps','plan_based_tps','late_events','ttft_s_99','chat','doc']].to_string(index=False))
    print('spread ms (shaped runs)',1000*np.ptp(np.vstack([rec[h]['rel'] for h in BWS]),axis=0).max())
    write(stats,out,'tcp_bw');write(per,out,'tcp_bw_pairs');write(flow,out,'tcp_bw_timing');write(clocks,out,'tcp_bw_fifo')
if __name__=='__main__':main(*map(Path,sys.argv[1:3]))
