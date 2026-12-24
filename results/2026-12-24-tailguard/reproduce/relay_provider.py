"""Aggregate independent production measurements for the route analysis.
Usage python -B relay_provider.py SCRATCH OUT.
Cohort comparisons are associations. The traces do not label deployments,
per-request P-D paths, or the cost of the transport mechanism.
"""
from pathlib import Path
import math,sys
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from collections import defaultdict, Counter
from relay_stats import get
from audit import write

def gateway(root):
    root=root/'free_reduced'
    t=get(root)
    w=pq.read_table(root/'chain.parquet',columns="week n j W prompt cached primary model".split(),
                    use_threads=False).to_pandas()
    w=w[w.primary & w.n.gt(1)].copy()
    clock=np.load(root/'gateway.npy',allow_pickle=False)
    assert len(w)==len(clock)
    w[['ttft','stream','elapsed','cluster','time']]=clock
    w=w[w.j>0].reset_index(drop=True)
    t=t.reset_index(drop=True)
    assert np.array_equal(t[['week','W','j','duration']].values,w[['week','W','j','elapsed']].values)
    for k in ['model','prompt','cached','ttft','stream','cluster','time']:t[k]=w[k]
    t['cr']=t.cached/t.prompt
    t['recorded']=t.cr.between(0,1)
    t['ok']=(t.stream==1)&(t.ttft>=0)&(t.ttft<=t.duration)
    t['uncached']=t.prompt-t.cached
    t['tokens_per_s']=t.uncached*1000/t.ttft.replace(0,np.nan)
    t['tpot']=(t.duration-t.ttft)/(t.out-1).replace(0,np.nan)
    t['start']=(t.duration.groupby(t.seg,sort=False).shift().fillna(0)+t.gap).groupby(t.seg,sort=False).cumsum()
    return t

def report(g,k,label):
    valid=g[g.recorded];low=valid[valid.cr<.5]
    ok=g[g.ok];both=g[g.ok & g.recorded];pair=both[both.cr<.5]
    return dict(feature=k,tag=str(label),n=len(g),session=g.session.nunique(),fresh=g.new.sum(),
                never=g.fresh_end.sum(),nonterm=g.no_last.sum(),provider_valid=len(valid),provider_low=len(low),
                provider_high=valid.cr.ge(.8).sum(),match=low.no_last.sum(),reported=valid.no_last.sum(),
                median_hit=valid.cr.median(),pooled_hit=valid.cached.sum()/max(1,valid.prompt.sum()),
                stream=len(ok),output=ok.out.sum(),elapsed_ms=ok.duration.sum(),median_out=ok.out.median(),
                ttft_ms=ok.ttft.median(),mean_ttft_ms=ok.ttft.mean(),p95_ttft_ms=ok.ttft.quantile(.95),
                p99_ttft_ms=ok.ttft.quantile(.99),mean_tpot_ms=ok.tpot.mean(),p50_tpot_ms=ok.tpot.median(),
                p50_new=ok.new.median(),both=len(both),both_low=len(pair),both_low_ttft_ms=pair.ttft.median(),
                both_low_p95_ttft_ms=pair.ttft.quantile(.95),uncached=pair.uncached.sum(),billed=pair.prompt.sum(),
                out_low=pair.out.sum(),low_time_ms=pair.duration.sum(),low_new=pair.new.sum())
def profiles(t):
    totals=[]
    for lab,mask in [('all',t.n>0),('low',t.low),('repeat',t.run>=2),
                     ('low_nonterm',t.low & ~t['last']),('repeat_nonterm',(t.run>=2) & ~t['last']),
                     ('high',(t.best/t.W>=.90) & ~t['last']),('high_provider',(t.cr>=.9) & t.recorded),
                     ('low_provider',t.cr.lt(.5) & t.recorded)]:
        totals.append(report(t[mask],'all',lab))
    r=t[(t.run>=2)&~t['last']]
    for col in ['week','cause','harness','model','complete']:
        for k,g in r.groupby(col):
            if len(g)>=10:totals.append(report(g,col,k))
    for k,g in r.groupby(['harness','cause']):
        if len(g)>=20:totals.append(report(g,'pair','/'.join(k)))
    for k,g in r.groupby(r.week.gt(12)):
        totals.append(report(g,'late',k))
    return totals


def matched(t):
    t=t[t.ok & t.recorded].reset_index(drop=True)
    b=t[(t.cr>=.90)&(t.best>=.90*t.W)]
    l=t[t.low & t.cr.lt(.5) & ~t['last']]
    numcols='start prompt ttft out duration seg j session week uncached cr run nonterm'.split()
    numcols[-1]='no_last'
    v={k:t[k].values for k in numcols}
    code=t.kind.values
    byseg={s:np.array(ix) for s,ix in b[b.seg.isin(l.seg)].groupby('seg',sort=False).groups.items()}
    row=[]
    for j in l.index:
        js=byseg.get(v['seg'][j])
        if js is None:continue
        rel=v['prompt'][js]/v['prompt'][j]
        delta=v['start'][js]-v['start'][j]
        ok=(rel>=.9)&(rel<=1.1)&(np.abs(delta)<=900000)&(code[js]==code[j])
        for k,r,d in zip(js[ok],rel[ok],delta[ok]):
            row.append((abs(d),j,int(k),int(d),r))
    edges=pd.DataFrame(row,columns=['dist','l','r','d','ratio']).sort_values(['dist','l','r'])
    def match(a):
        use=set();ix=[]
        for k,x,y in a[['l','r']].itertuples():
            if x in use or y in use:continue
            use.add(x);use.add(y);ix.append(k)
        assert len(use)==2*len(ix)
        q=a.loc[ix].copy()
        for k in numcols:
            q[k]=v[k][q.l.values];q['ref_'+k]=v[k][q.r.values]
        assert q.seg.eq(q.ref_seg).all() and (q.ratio.between(.90,1.10)).all()
        return q
    def output(q,tag,name,n):
        diff=q.ttft-q.ref_ttft
        avg=diff.groupby(q.session).mean()
        return dict(group=tag,contrast=name,eligible=n,pairs=len(q),share=len(q)/n,
           sessions=len(avg),sessions_positive=(avg>0).sum(),before=(q.d<0).sum(),dist=q.dist.median(),
           ratio=q.ratio.median(),low_ms=q.ttft.median(),high_ms=q.ref_ttft.median(),mean_ms=diff.mean(),
           diff_ms=diff.median(),delta25=diff.quantile(.25),delta75=diff.quantile(.75),
           session_median=avg.median(),p_late=(diff>0).mean(),mean_uncached=(q.uncached-q.ref_uncached).mean(),
           input=q.prompt.median(),hit=q.cr.median(),target_output=q.out.sum(),ref_output=q.ref_out.sum(),
           target_total_ms=q.duration.sum(),ref_total_ms=q.ref_duration.sum(),mass=q.no_last.sum(),
           low_p90=q.ttft.quantile(.90),high_p90=q.ref_ttft.quantile(.90),
           duration_delta=(q.duration-q.ref_duration).median())
    summary=[]
    for tag,a in [('low',l),('repeat',l[l.run>=2])]:
        z=edges[edges.l.isin(a.index)]
        q=match(z)
        summary.append(output(q,tag,'nearest',len(a)))
        for key,z1 in [('prior',z[z.d<0]),('after',z[z.d>0]),('3min',z[z.dist<=180000]),
                       ('strict',z[(z.dist<=180000)&z.ratio.between(.97,1.03)])]:
            summary.append(output(match(z1),tag,key,len(a)))
        for wk,u in q.groupby('week'):
            if len(u)>=10:summary.append(output(u,tag,'week'+str(wk),a.week.eq(wk).sum()))
    return summary

def main():
    scratch,out=map(Path,sys.argv[1:3])
    t=gateway(scratch)
    write(profiles(t),out,'relay_provider')
    write(matched(t),out,'relay_match')
    print('request, valid, streaming valid, missing, over, negative_ttft, beyond',len(t),
          t.recorded.sum(),t.ok.sum(),(t.cr<0).sum(),(t.cr>1).sum(),(t.ttft<0).sum(),(t.ttft>t.duration).sum())
if __name__=='__main__':main()
