"""Cross-influence checks for Sunghyun Jun (2026), Chunk First E5. CC BY 4.0.
No source prompts, no assumed latent engine activity. Times in ms except *_s and *_tps.
Only fixed 4096 -> 512 random runs here. Requires public_tcp.py and tcp_more.py.
"""
from pathlib import Path
import sys
import numpy as np,pandas as pd
from audit import write
from tcp_series import read

def get(src,r):
    v=read(src,r.run)
    ok=v['ok'];n=len(ok)
    assert ok.sum()==r.ok and n==r.n and r.ok*512==r.out
    seed=int(float(r.rate)*1000)+7  # run_E5.sh L49-52, not the D2 seed
    r0=np.random.RandomState(seed).gamma(1,1/float(r.rate),size=n).cumsum()
    r0*=n/float(r.rate)/r0[-1]*1e3
    assert (v['outlen'][ok]==512).all() and (v['inlen'][ok]==4096).all()
    assert (np.diff(v['indptr'])[ok]==511).all()
    a=v['start']
    # Retain failed positions and never splice subsequent position IDs.
    g=np.full((n,511),np.nan)
    for i in np.flatnonzero(ok):
        g[i]=v['gaps'][v['indptr'][i]:v['indptr'][i+1]]
    f=np.column_stack([v['ttft'],v['ttft'][:,None]+g.cumsum(1)])
    f[~ok,:]=np.nan
    assert abs(f[ok,-1]-v['e2e'][ok]).max()<1e-6
    err=np.abs((a-r0+r0[0])[ok]).max()
    active=np.nanmax(a+f[:,-1])
    d=dict(run=r.run,config=r.config,rate=r.rate,seed=seed,n=n,ok=r.ok,err=r.errors,out=r.out,elapsed_s=r.duration,tps=r.tps,
       t0_ms=r0[0],active_s=active/1000,active_tps=r.out/active*1000,plan_s=r.duration-r0[0]/1e3,plan_tps=r.out/(r.duration-r0[0]/1e3),
       arrival_err_ms=err,timer_resid_ms=1000*r.duration-active-r0[0],
       last_pos=np.nanargmax(a+f[:,-1]),late_order=(np.diff(a[ok])<0).sum())
    for k,vv in [('first',f[ok,0]),('end',f[ok,-1]),('avg',g[ok].mean(1)),('gap',g[ok].max(1))]:
        d[k+'_avg']=vv.mean()
        for q in [50,90,99]:d[k+str(q)]=np.percentile(vv,q)
    d.update(chat=((f[ok,0]<=1000)&(g[ok].max(1)<=50)).sum(),doc=((f[ok,0]<=3000)&(g[ok].max(1)<=250)).sum(),
          step50=(g>50).sum(),step100=(g>100).sum(),median_step=np.nanmedian(g),median_short=np.nanmedian(g[g<=100]),
          min_over100=g[g>100].min(initial=np.inf) if (g>100).any() else np.nan,
          max_le100=g[g<=100].max(),regular50_per_job=np.nanmean(np.minimum(g,50).sum(1)),
          excess50_per_job=np.nanmean(np.maximum(g-50,0).sum(1)))
    return d,(a,g,f,ok)

def compare(base,test,key):
    s,(a,g,f,ok)=base;r,(b,h,t,on)=test
    use=ok&on;pos=np.flatnonzero(use)
    assert s['n']==r['n'] and s['rate']==r['rate']
    diff=t[use]-f[use]
    absolute=diff+(b[use]-a[use])[:,None]
    label=dict(ref=s['config'],test=r['config'],rate=s['rate'])
    def included(A):return A[use]
    k=dict(**label,n=len(a),paired=len(pos),base_out=s['out'],test_out=r['out'],base_s=s['elapsed_s'],test_s=r['elapsed_s'],
        base_tps=s['tps'],test_tps=r['tps'],relative_pct=100*(r['tps']/s['tps']-1),
        base_plan_tps=s['plan_tps'],test_plan_tps=r['plan_tps'],relative_plan_pct=100*(r['plan_tps']/s['plan_tps']-1),
        offset_max_ms=abs((b-a)[use]).max(),base_last=s['last_pos'],test_last=r['last_pos'],base_chat=s['chat'],test_chat=r['chat'],
        base_doc=s['doc'],test_doc=r['doc'],test_first50=r['first50'])
    q=pd.DataFrame(dict(**label,pos=pos,base_start=included(a),test_start=included(b),
           base_first=included(f)[:,0],test_first=included(t)[:,0],base_end=included(f)[:,-1],test_end=included(t)[:,-1],
           first_delta=diff[:,0],end_delta=diff[:,-1],end_absolute=absolute[:,-1],
           base_peak=included(g).max(1),test_peak=included(h).max(1),
           base_long=(included(g)>100).sum(1),test_long=(included(h)>100).sum(1),
           earlier=(diff<0).sum(1),earlier_absolute=(absolute<0).sum(1)))
    for threshold in [30,40,50,100,150,180]:
        cap=(np.minimum(included(h),threshold)-np.minimum(included(g),threshold)).sum(1)
        over=(np.maximum(included(h)-threshold,0)-np.maximum(included(g)-threshold,0)).sum(1)
        assert abs(diff[:,0]+cap+over-diff[:,-1]).max()<1e-6
        k['cap'+str(threshold)]=cap.mean();k['excess'+str(threshold)]=over.mean()
        if threshold==50:q['cap_delta']=cap;q['excess_delta']=over
    w=pd.DataFrame(dict(**label,item=np.arange(1,513),avg_diff=diff.mean(0),median_diff=np.median(diff,axis=0),
             p90_diff=np.quantile(diff,.9,axis=0),earlier=(diff<0).sum(0),
             earlier_absolute=(absolute<0).sum(0),avg_abs_diff=absolute.mean(0)))
    for name in ['avg_diff','median_diff','p90_diff','avg_abs_diff']:
        late=w[w[name]>=0].item
        k['from_'+name]=(late.max()+1 if len(late) else 1) if np.any(w[name].iloc[-1]<0) else np.nan
    k.update(earlier_end=(q.end_delta<0).sum(),earlier_end_abs=(q.end_absolute<0).sum(),
         earlier_first=(q.first_delta<0).sum(),earlier_first_abs=(absolute[:,0]<0).sum(),
         lower_peak=(q.test_peak<q.base_peak).sum(),low_peak_and_end=((q.test_peak<q.base_peak)&(q.end_delta<0)).sum(),
         first_delta=q.first_delta.mean(),end_delta=q.end_delta.mean(),peak_delta=(q.test_peak-q.base_peak).mean(),
         gap_over100_base=q.base_long.sum(),gap_over100_test=q.test_long.sum())
    return k,q,w

def overlap(base,nrep):
    # No use of replica ID to form pairs, nor of new events to detect long pairs.
    meta,(a,g,f,ok)=base
    assert ok.all()
    key=dict(config=meta['config'],rate=meta['rate'])
    n=len(a);M=np.arange(n)
    first=a+f[:,0];last=a+f[:,-1]
    v,h=np.nonzero((g[:,:-1]>100)&(g[:,1:]>100)&(g[:,:-1]>g[:,1:]))
    assert len(v)>0
    t0=a[v]+f[v,h];t1=a[v]+f[v,h+1];t2=a[v]+f[v,h+2]
    # Active on the client at the arrival of the newly submitted request?
    # Only use timestamp difference to select an event, not the RR assignment.
    dd=first[None,:]-t2[:,None]
    dd[v[:,None]==M[None,:]]=np.inf
    j=np.argmin(abs(dd),axis=1)
    tol=1.
    def info(shift):
        near=(abs(dd-shift)<=tol)
        count=near.sum(1)
        parity=(M[None,:]-v[:,None])%nrep==0
        return dict(**key,shift_ms=shift,pairs=len(j),near=sum(count>0),unique=sum(count==1),
                    match_rr=np.sum((near&parity).any(1)),
                    match_other=np.sum((near&~parity).any(1)))
    shifts=[info(sh) for sh in [-500,-250,-100,-50,-10,-5,0,5,10,50,100,250,500]]
    only=(abs(dd)<=tol).sum(1)==1
    q=pd.DataFrame(dict(**key,victim=v,prior_item=h+1,first_gap=t1-t0,second_gap=t2-t1,
               start=t0,middle=t1,stop=t2,nearest=j,offset=first[j]-t2,unique=only,
               new_later=j>v,same_mod=(j-v)%nrep==0,submit_before=a[j]<=t0,
               overlaps_from_start=first[v]<a[j],new_start=a[j],new_first=first[j]))
    # Independent prediction from being in service at submission or at the first event.
    E=pd.crosstab(q.loc[only,'victim'],q.loc[only,'nearest']).reindex(index=M,columns=M,fill_value=0).to_numpy()
    same=(M[None,:]-M[:,None])%nrep==0
    pending=(first[:,None]<a[None,:])&(last[:,None]>=first[None,:]-tol)
    stats=[]
    for relation,over in [('after_submit_until_first',pending),('older_at_first_with_400ms_margin',
                       (first[:,None]<first[None,:]-400)&(last[:,None]>=first[None,:]-tol))]:
        for group,mask in [('same_mod',same),('other_mod',~same)]:
            sel=over&mask
            stats.append(dict(**key,rule=relation,group=group,n_pairs=sel.sum(),match=(sel&(E>0)).sum(),all_hit=(E>0).sum()))
    by=q[q.unique].groupby('nearest')
    groups=by.agg(fanout=('victim','nunique'),events=('victim','size'),begin_lo=('start','min'),
              begin_hi=('start','max'),stop_lo=('stop','min'),stop_hi=('stop','max'),
              duration1=('first_gap','median'),duration2=('second_gap','median')).reindex(M)
    groups['fanout']=groups.fanout.fillna(0).astype(int)
    groups['same_exposed']=(pending&same).sum(0);groups['diff_exposed']=(pending&~same).sum(0)
    groups['at']=a;groups['first']=first;groups['pos']=M
    groups['config']=key['config'];groups['rate']=key['rate']
    extra=(g>100)
    extra[v,h]=False;extra[v,h+1]=False
    partial=extra.sum()
    tailonly=extra[:,-1].sum()
    positive=groups[groups.fanout>0]
    report=dict(**key,n=n,total100=(g>100).sum(),pairs=len(v),other=partial,other_final=tailonly,
             unique=only.sum(),later_unique=(only & (j>v)).sum(),submit_unique=(only & (a[j]<=t0)).sum(),
             mod_unique=(only & ((j-v)%nrep==0)).sum(),max_abs_diff=abs(first[j]-t2).max(),
             matched_arrivals=len(positive),fanout_median=positive.fanout.median(),fanout_max=positive.fanout.max(),
             begin_max_spread=(positive.begin_hi-positive.begin_lo).max(),
             stop_max_spread=(positive.stop_hi-positive.stop_lo).max(),
             min_first_gap=(t1-t0).min(),max_first_gap=(t1-t0).max(),
             min_second_gap=(t2-t1).min(),max_second_gap=(t2-t1).max())
    if n==180 and nrep==2:
        assert report['total100']==3106 and report['pairs']==1551 and report['unique']==1551
        assert partial==tailonly==4 and np.all(first[j]-t2<.5) and report['max_abs_diff']<.5
        assert (j>v).all() and ((j-v)%2==0).all() and (a[j]<=t0).all()
    return report,groups,q,shifts,stats

def main(src,out):
    j=pd.read_csv(out/'tcp_raw_runs_early.csv',dtype={'rate':str})
    y=j[(j.stage=='E5')&(j.workload=='random')]
    assert len(y)==30
    records={(r.config,r.rate):get(src,r) for r in y.itertuples()}
    comp=[];req=[];trend=[];reports=[];groups=[];ev=[];shifts=[];stats=[]
    for (k,r),t in records.items():
        m,c=k.split('_')
        if c in ('B2','B3'):
            if m=='31':
                w,l,e,sh,z=overlap(t,int(c[-1]));reports.append(w);groups.append(l);ev.append(e);shifts.extend(sh);stats.extend(z)
            continue
        b=records[(m+('_B2' if c=='1P1D' else '_B3'),r)]
        w,q,h=compare(b,t,(k,r))
        comp.append(w);req.append(q);trend.append(h)
    check=pd.DataFrame([r[0] for r in records.values()])
    assert check[['n','ok','out']].sum().tolist()==[11515,11514,5895168]
    assert check.arrival_err_ms.max()<8.65 and check.timer_resid_ms.abs().max()<3.90
    assert check.late_order.max()==0
    pivot,=[c for c in comp if c['ref']=='31_B2' and float(c['rate'])==1.]
    assert (pivot['earlier_first'],pivot['earlier_end'],pivot['earlier_end_abs'])==(0,157,157)
    assert pivot['from_avg_diff']==182 and pivot['from_median_diff']==193 and pivot['base_last']==pivot['test_last']==179
    for key,data in [('runs',[r[0] for r in records.values()]),('arms',comp),('requests',pd.concat(req)),
           ('progress',pd.concat(trend)),('match',reports),('arrivals',pd.concat(groups)),('events',pd.concat(ev)),
           ('shift',shifts),('control',stats)]:
        write(data,out,'busy_'+key)
    print(pd.DataFrame(comp)[['ref','test','rate','paired','relative_pct','earlier_first','earlier_end','first_delta','cap50','excess50','end_delta','from_avg_diff']].round(2).to_string(index=False))
    print(pd.DataFrame(reports).round(4).to_string(index=False))
    print(pd.DataFrame([r[0] for r in records.values()])[['arrival_err_ms','timer_resid_ms','late_order']].describe())
if __name__=='__main__':main(*map(Path,sys.argv[1:3]))
