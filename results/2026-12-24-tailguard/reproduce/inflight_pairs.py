"""Local admission versus visible stalls. No GPU events are inferred from host timestamps.
Measurements are paired by bandwidth, D, original request and output index, not by latency.
All intervals in milliseconds. Thresholds are descriptive, not predefined service levels.
"""
from pathlib import Path
import sys
import pandas as pd,numpy as np
from audit import write
K=['series','arm','decode']
S=K+['step']
J=K+['id']
EPS=[30,40,50,60,75,80,90,100,110,120,125,150,180,200]
PAYLOAD=106332160

def load(out):
    j=pd.read_csv(out/'inflight_jobs.csv')
    t=pd.read_csv(out/'inflight_items.csv.gz')
    t=t.merge(j[J+['prompt','wire_B','out','hits0','hits1']],on=J,validate='m:1')
    t=t.sort_values(S+['id']).reset_index(drop=True)
    first=t[t.item==1][S+['id','prompt','wire_B','hits0','hits1','client_ns','sample_ns']]
    assert len(first)==816 and not first.duplicated(S).any()
    t=t.merge(first.rename(columns={k:'arr_'+k for k in first.columns if k not in S}),on=S,how='left',validate='m:1')
    assert (t.entry==t.arr_id.notna()).all()
    assert (t[t.entry==1].sample_ns==t[t.entry==1].arr_sample_ns).all()
    t['post']=(t.client_ns-t.sample_ns)/1e6
    t['run']=(t.sample_ns-t.begin_ns)/1e6
    t['earlier']=(t.arr_client_ns-t.client_ns)/1e6
    t['sid']=t.id.str.rsplit('-',n=1).str[0]
    g=t.groupby(J,sort=False)
    t['sample']=g.sample_ns.diff()/1e6
    t['gap']=g.client_ns.diff()/1e6
    t['delta']=g.post.diff()
    t['wait']=t['sample']-t.run
    t['old_size']=g['size'].shift(1)
    t['next_post']=g.post.shift(-1)
    t['previous_post']=g.post.shift(1)
    assert (t.gap.dropna()>=0).all() and np.allclose(t['sample']+t.delta,t.gap,atol=1.e-6,equal_nan=True)
    t['from_start']=g.cumcount()
    t['remaining']=t.out-t.item
    t['first_long']=(t['sample']>100)
    for offset in [1,2,3,4,5,6,7,8,9,10]:
        t['cs'+str(offset)]=g.gap.shift(-offset)
        t['ws'+str(offset)]=g['sample'].shift(-offset)
        t['ce'+str(offset)]=g.gap.shift(offset)
        t['we'+str(offset)]=g['sample'].shift(offset)
        if offset<=5:
            t['ne'+str(offset)]=g.entry.shift(-offset)
            t['pe'+str(offset)]=g.entry.shift(offset)
    # Exclude additional arrivals both before and after the matched index.
    t['iso5']=((t.item>=7)&(t.remaining>=5)&(t[['ne'+str(k) for k in range(1,6)]+['pe'+str(k) for k in range(1,6)]].sum(axis=1)==0))
    t['span']=t[['gap']+['cs'+str(h) for h in range(1,6)]].sum(axis=1,min_count=6)
    t['work6']=t[['sample']+['ws'+str(h) for h in range(1,6)]].sum(axis=1,min_count=6)
    t['before5']=t[['ce'+str(h) for h in range(1,6)]].mean(axis=1,skipna=False)
    t['before5worker']=t[['we'+str(h) for h in range(1,6)]].mean(axis=1,skipna=False)
    t['tail6']=t.span-t.work6
    return t,j

def describe(t,j,out):
    k=t[t.item>1]
    assert len(k)==93480
    assert len(k[k.entry==1])==333
    assert (k[k.entry==1].earlier>0).all()
    counts=[];threshold=[];items=[]
    for (series,arm),z in t.groupby(K[:2]):
        v=z[z.item>1].copy()
        e=v[v.entry==1]
        n=z[z.item==1]
        jj=j.query('series==@series and arm==@arm')
        assert len(jj)==len(n)
        job=v.groupby('id',sort=False).agg(worker=('sample','mean'),client=('gap','mean'),
               worker_peak=('sample','max'),client_peak=('gap','max'),new=('entry','sum'),max_item=('gap','idxmax'))
        job['peak_entry']=v.loc[job.max_item].entry.values
        for q in [30,40,50,75,100,125]:
            job['visit_over'+str(q)]=((v.gap>q)&(v.entry==1)).groupby(v.id).sum()
            job['n_over'+str(q)]=(v.gap>q).groupby(v.id).sum()
        jj=jj.set_index('id').join(job.drop(columns='max_item'))
        jj['firstlag']=(jj.client_first_ns-jj.first_item_ns)/1e6
        jj['endlag']=(jj.client_last_ns-jj.last_item_ns)/1e6
        assert np.allclose((jj.worker-jj.client)*(jj.out-1),jj.firstlag-jj.endlag,atol=1e-6)
        items.append(jj.reset_index()[J+['prompt','out','worker','client','firstlag','endlag','worker_peak','client_peak','peak_entry','new']+
                          [c for c in job if 'over' in c]])
        cut=420. if series=='diag' and arm=='B' else jj.finish_ns.max()/1e9
        base=dict(series=series,arm=arm,n=len(n),out=len(z),duration=cut,cutoff_only=int(series=='diag' and arm=='B'),
                tps=len(z)/cut if cut!=420. else np.nan,steps=z.drop_duplicates(S).shape[0],gaps=len(v),
                admissions=len(e.drop_duplicates(S)),victim_gaps=len(e),victim_requests=e.id.nunique(),victim_sessions=e.sid.nunique(),
                peak_at_entry=job.peak_entry.sum(),post_gt100=((e.gap>100)&(e['sample']<=100)).sum(),
                client100=(v.gap>100).sum(),join100=(e.gap>100).sum(),join100_req=e[e.gap>100].id.nunique(),
                any100_req=(job.client_peak>100).sum(),join100_sse_earlier=(e[e.gap>100].earlier>0).sum(),
                worker100=(v['sample']>100).sum(),worker_entry100=(e['sample']>100).sum(),common100=((e.gap>100)&(e['sample']>100)).sum())
        for name,vals in [('entry',e.gap),('worker_entry',e['sample']),('nonentry',v[v.entry==0].gap),
                          ('avg',job.client),('worker_avg',job.worker),('client_peak',job.client_peak),('worker_peak',job.worker_peak)]:
            base[name+'_mean']=vals.mean()
            for p in [50,90,99]:base[name+str(p)]=vals.quantile(p/100)
        counts.append(base)
        for h in EPS:
            u=v.gap>h;w=v['sample']>h;on=v.entry==1
            threshold.append(dict(series=series,arm=arm,threshold=h,n=len(v),entries=on.sum(),client=u.sum(),
                 client_entry=(u&on).sum(),client_off=(u&~on).sum(),worker=w.sum(),worker_entry=(w&on).sum(),
                 both=(u&w).sum(),both_entry=(u&w&on).sum(),unique=(job.client_peak>h).sum(),
                 worker_only_req=((job.worker_peak>h)&(job.client_peak<=h)).sum(),
                 client_only_req=((job.client_peak>h)&(job.worker_peak<=h)).sum(),
                 avg=(job.client>h).sum(),post_contrib=(v.gap-h).clip(lower=0).sum(),entry_contrib=(e.gap-h).clip(lower=0).sum()))
    write(counts,out,'inflight_summary');write(threshold,out,'inflight_threshold')
    write(pd.concat(items,ignore_index=True),out,'inflight_streams')
    print(pd.DataFrame(counts).iloc[:,:23].to_string(index=False))
    print('arms of client events at entry: total',k.entry.sum(),'of all',len(k))
    print(pd.DataFrame(threshold).groupby('threshold')[['client','client_entry','worker','worker_entry','both_entry','avg']].sum().to_string())

def matched(t,out):
    k=t[t.item>1]
    e=k[k.entry==1]
    ctl=k[k.entry==0]
    ref=K[1:]+['id','item']
    assert not e.duplicated(['series']+ref).any()
    # Same bandwidth + opposite run series: at most one unexposed control.
    p=e.merge(ctl,on=ref,suffixes=('','_ctl'),validate='m:m')
    assert (p.series!=p.series_ctl).all() and not p.duplicated(['series']+ref).any()
    for col in ['prompt','out','sid']:assert (p[col]==p[col+'_ctl']).all()
    cols=['series','series_ctl','arm','decode','sid','id','step','step_ctl','item','prompt','out','size','size_ctl','old_size','old_size_ctl',
          'iso5','iso5_ctl','arr_id','arr_prompt','arr_wire_B','arr_hits0','earlier']
    delta=['gap','sample','run','wait','delta','post','next_post','previous_post','span','work6','tail6','before5','before5worker']
    x=p[cols].copy()
    for c in delta:
        x[c]=p[c];x[c+'_control']=p[c+'_ctl']
        x['diff_'+c]=p[c]-p[c+'_ctl']
    write(x,out,'inflight_pairs')
    def one(title,v):
        u=x.loc[v.index]
        q=dict(subset=title,n=len(u),requests=u.id.nunique(),sessions=u.sid.nunique(),
               entries=u.drop_duplicates(S).shape[0],gap_larger=(u.diff_gap>0).sum(),
               long=(u.gap>100).sum(),control_long=(u.gap_control>100).sum(),
               span_more=(u.diff_span>0).sum(),complete=u.span.notna().sum())
        for c in delta:
            d=u['diff_'+c]
            q[c+'_mean']=d.mean();q[c+'_median']=d.median()
        for group,name in [('sid','victim'),('arr_id','new')]:
            g=u.assign(by=(u[group].str.rsplit('-',n=1).str[0] if name=='new' else u[group])).groupby('by')
            if len(g)<2:continue
            mean=g.diff_gap.mean()
            lo=(u.diff_gap.sum()-g.diff_gap.sum())/(len(u)-g.diff_gap.size())
            q[name+'_equal']=mean.mean();q[name+'_min_omit']=lo.min();q[name+'_max_omit']=lo.max()
            q[name+'_pos']=(mean>0).sum();q[name+'_n']=len(g)
        return q
    trends=[];summary=[]
    for tag,mask in [('all',p.index==p.index),('5G',p.arm=='A'),('1G',p.arm=='B'),
              ('pilot_adds',p.series=='pilot'),('diag_adds',p.series=='diag'),
              ('common_payload',p.arr_wire_B==PAYLOAD),('no_other5',p.iso5&p.iso5_ctl),
              ('same_previous',p.iso5&p.iso5_ctl&(p.old_size==p.old_size_ctl)),
              ('same_result',p.iso5&p.iso5_ctl&(p['size']==p['size_ctl'])),
              ('before_first_error', (p.client_ns<np.where(p.arm=='A',106e9,35e9))&(p.client_ns_ctl<np.where(p.arm=='A',106e9,35e9))),
              ('single_incumbent',p.iso5&p.iso5_ctl&(p.old_size==1)&(p.old_size_ctl==1))]:
        v=p[mask]
        if v.empty:continue
        summary.append(one(tag,v))
        for idx in range(-10,11):
            a,b=('gap','sample') if idx==0 else (('cs'+str(idx),'ws'+str(idx)) if idx>0 else ('ce'+str(-idx),'we'+str(-idx)))
            q=v[v[a].notna() & v[a+'_ctl'].notna()]
            rec=dict(subset=tag,offset=idx,n=len(q))
            for label,c in [('client',a),('worker',b)]:
                d=q[c]-q[c+'_ctl'];rec.update({label:q[c].mean(),label+'_ctl':q[c+'_ctl'].mean(),
                       label+'_diff':d.mean(),label+'_med':d.median(),label+'_positive':(d>0).sum()})
            trends.append(rec)
    write(summary,out,'inflight_same_arm')
    write(trends,out,'inflight_aligned')
    print(pd.DataFrame(summary)[['subset','n','sessions','entries','gap_larger','long','control_long','gap_mean','sample_mean','delta_mean','span_mean','work6_mean','before5_mean']].round(2).to_string(index=False))
    return p

def detail(t,j,out):
    k=t[t.item>1]
    e=k[k.entry==1]
    write(e[S+['id','item','prompt','size','old_size','arr_id','arr_prompt','arr_wire_B','arr_hits0','sample','gap','delta','post','previous_post','next_post','earlier','span','work6','tail6','before5']],out,'inflight_exposed')
    bins=[];equal=[]
    for name,sub in [('all',e),('fixed',e[e.arr_wire_B==PAYLOAD]),('fixed_1to2',e[(e.arr_wire_B==PAYLOAD)&(e['size']==2)&(e.old_size==1)])]:
        for split,y in [('all',sub),('pilot',sub.query('series=="pilot"')),('diag',sub.query('series=="diag"'))]:
            for tag,mask in [('at_most_20k',y.arr_prompt<=20000),('20_to_80k',(y.arr_prompt>20000)&(y.arr_prompt<=80000)),('over_80k',y.arr_prompt>80000),('over_100k',y.arr_prompt>100000)]:
                q=y[mask]
                if not len(q):continue
                rec=dict(group=name,subset=split,bucket=tag,n=len(q),jobs=q.drop_duplicates(S).shape[0],nlong=(q.gap>100).sum())
                for s in ['gap','sample','delta','post','earlier','next_post','span','before5']:
                    rec[s]=q[s].mean();rec[s+'_med']=q[s].median()
                bins.append(rec)
            # Distinct new jobs, equally weighted, to avoid counting an admission more when two live requests are exposed.
            uu=y.groupby(S)[['arr_prompt','gap','sample','next_post','post','earlier','delta']].mean().reset_index()
            for field in ['gap','sample','next_post','post','earlier','delta']:
                h=uu[['arr_prompt',field]].dropna()
                if len(h)<3:continue
                b,a=np.polyfit(h.arr_prompt/1e3,h[field],1)
                equal.append(dict(group=name,subset=split,metric=field,n=len(h),r=h.arr_prompt.corr(h[field]),
                             slope_ms_per_1k=b,intercept_ms=a))
    for name,sub in [('new_arrival',t),('new_alone',t[t['size']==1])]:
        for item in range(1,13):
            y=sub[sub.item==item]
            b,a=np.polyfit(y.prompt/1e3,y.post,1)
            equal.append(dict(group=name,subset=str(item),metric='post',n=len(y),r=y.prompt.corr(y.post),
                             slope_ms_per_1k=b,intercept_ms=a,avg_post=y.post.mean(),worker=y['sample'].mean(),client=y.gap.mean()))
    write(bins,out,'inflight_context');write(equal,out,'inflight_lag')
    print(pd.DataFrame(bins).query('group=="fixed" and subset=="all"')[['bucket','n','jobs','nlong','gap','sample','delta','earlier','span']].round(2))
    print('old before new',sum(e.earlier>0),e.earlier.describe())
    # Both D endpoints serve the same host-side client. Compare old streams at the
    # closest sample, and over an equal wall-time window, in the unaffected group.
    cases=[]
    for (seq,arm),v in t.groupby(K[:2]):
        q=v[(v.item>1)].copy()
        same={d:u.sort_values('sample_ns') for d,u in q.groupby('decode')}
        for r in v[v.item==1].itertuples():
            time=r.sample_ns
            other='D1' if r.decode=='D0' else 'D0'
            u=same[r.decode]
            a=u[u.step==r.step]
            if a.empty:continue
            z=same[other]
            x=z[(z.sample_ns>=time-50e6)&(z.sample_ns<=time+50e6)]
            if x.empty or ((v.decode==other)&(v.item==1)&((v.sample_ns-time).abs()<=50e6)).any():continue
            y=u[(u.sample_ns>=time-50e6)&(u.sample_ns<=time+50e6)]
            loc=(x.sample_ns-time).abs().min()
            b=x[(x.sample_ns-time).abs()==loc]
            rec=dict(series=seq,arm=arm,decode=r.decode,step=r.step,new=r.id,prompt=r.prompt,other_dt_ms=loc/1e6)
            for l,w in [('at',a),('other',b),('win',y),('otherwin',x)]:
                rec[l+'_count']=len(w)
                for k0 in ['gap','sample','post','delta']:rec[l+'_'+k0]=w[k0].max()
            cases.append(rec)
    both=pd.DataFrame(cases)
    write(both,out,'inflight_peer')
    print('both end points',both.shape)
    for c1,c2 in [('at','other'),('win','otherwin')]:
        q=both[both.other_dt_ms<=25]
        print([(a,round(q[a+'_gap'].mean(),2),sum(q[a+'_gap']>100)) for a in [c1,c2]],len(q))

def main(out):
    t,j=load(out)
    describe(t,j,out);matched(t,out);detail(t,j,out)
if __name__=='__main__':main(Path(sys.argv[1]))
