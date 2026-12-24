"""Test which observations survive stronger controls, at the measured clocks only.
All plots and tables describe fixed events, not an intervention in admission or decode.
"""
from pathlib import Path
import sys,collections
import numpy as np,pandas as pd
from audit import write
from tcp_series import a_stream,play
from inflight_pairs import K,S,J,PAYLOAD
def controls(t,j,out):
    # Label entries by the triggering (new) request, and each pause by the older stream.
    e=pd.read_csv(out/'inflight_exposed.csv')
    tc=pd.read_csv(out/'action_jobs.csv')
    c=tc[['series','arm','id','ncall','call_end','param_end','name_end','L']].copy()
    v=e.merge(c,on=['series','arm','id'],validate='m:1')
    v=v.merge(tc[['series','arm','id','low','exact','hit','wire','p','d','ready']].rename(columns={'id':'arr_id'}),
               on=['series','arm','arr_id'],validate='m:1')
    assert (v.arr_wire_B==v.wire).all()
    v['mid']=v.item<=v.param_end
    v['remaining']=v.L-v.item
    v['short']=v.exact<=512
    v['late']=v.gap>100
    v['lagged']=(v.gap>100)&(v['sample']<=100)
    write(v[['series','arm','decode','step','id','item','L','arr_id','remaining','late','lagged','mid','arr_prompt','low','exact','short','hit','gap','sample']],out,'inflight_tools')
    parts=[]
    for k,g in v.groupby(['series','arm']):
        for lab,h in [('all',g),('above100',g[g.late]),('above150',g[g.gap>150])]:
            n=h.drop_duplicates(S)
            parts.append(dict(series=k[0],arm=k[1],subset=lab,n=len(h),p_low=h.low.sum(),p_short=h.short.sum(),hit_median=h.hit.median(),
                       old_tool=h.ncall.sum(),old_in_params=h.mid.sum(),old_rem_med=h.remaining.median(),
                       old_le10=(h.remaining<=10).sum(),unique_new=len(n),new_low=n.low.sum(),new_short=n.short.sum()))
    write(parts,out,'inflight_incidents')
    # No change to actual service or upstream SLO. Delivery pacing test on frozen client times.
    curves=[]
    for ss,z in t.groupby(K[:2]):
        trajectories=[(a.client_ns.to_numpy()-a.client_ns.iat[0])*1e-6 for _,a in z.groupby('id')]
        for gap in [30,50,75,100,125,150]:
            w=np.array([a_stream(u,gap) for u in trajectories])
            for d0 in [0,10,20,30,50,75,100,150,200]:
                ok=(w[:,0]<=1.e-6)&(w[:,1]<=d0+1.e-6)
                curves.append(dict(series=ss[0],arm=ss[1],n=len(w),gap=gap,budget=d0,
                    pass_count=ok.sum(),fail_first=(w[:,0]>1e-6).sum(),min_hold_p90=np.percentile(w[:,1],90)))
                if gap in [50,100] and d0 in [0,50,150]:
                    actual=np.array([np.diff(play(u,gap,d0)).max()<=gap+1.e-6 for u in trajectories])
                    assert np.array_equal(actual,ok)
    write(curves,out,'inflight_playout')
    # Triple-match same arm, index and payload. Windows contain the new arrival, not the control's own entry.
    p=pd.read_csv(out/'inflight_pairs.csv')
    r=[]
    for name,sel in [('any',np.ones(len(p),bool)),('fixed',p.arr_wire_B==PAYLOAD),('same_prior',p.iso5&p.iso5_ctl&(p.old_size==p.old_size_ctl))]:
        w=p[sel].copy()
        for tag,h in [('all',w),('small',w[w.arr_prompt<=20000]),('large',w[w.arr_prompt>80000])]:
            q=h.dropna(subset=['span','span_control'])
            row=dict(group=name,subset=tag,n=len(h),complete=len(q),n_victim=h.sid.nunique(),distinct_new=len(h.drop_duplicates(S)),
                gap=h.diff_gap.mean(),worker=h.diff_sample.mean(),after=h.diff_delta.mean(),
                gap_six_available=q.diff_gap.mean(),span=q.diff_span.mean(),tail=q.diff_tail6.mean(),
                worker_six=q.diff_work6.mean(),n_long=(h.gap>100).sum())
            r.append(row)
    write(r,out,'inflight_fixed_pairs')
def bandwidth(t,j,out):
    k=t[t.item>1].copy()
    common=[];by_step=[];main=[]
    for s in ['pilot','diag']:
        m=t[t.series==s]
        a=m[m.arm=='A']
        b=m[m.arm=='B']
        u=a.merge(b,on=['id','decode','item'],suffixes=('_a','_b'),validate='1:1')
        val=u[u.item>1].copy()
        val['cat']=np.select([val.entry_a.eq(1)|val.entry_b.eq(1),val.size_a>val.size_b,val.size_a<val.size_b],
             ['entry_either','smaller_B','larger_B'],default='same')
        for name,q in [('all',val),('both_solo',val[(val.size_a==1)&(val.size_b==1)])]+list(val.groupby('cat')):
            by_step.append(dict(series=s,subset=name,n=len(q),requests=q.id.nunique(),sum_worker_ms=(q.sample_b-q.sample_a).sum(),
                  sum_client_ms=(q.gap_b-q.gap_a).sum(),mean_worker_a=q.sample_a.mean(),mean_worker_b=q.sample_b.mean(),
                  mean_client_a=q.gap_a.mean(),mean_client_b=q.gap_b.mean(),sum_post_delta=(q.delta_b-q.delta_a).sum()))
        jj=j[j.series==s]
        w=jj[jj.arm=='A'].merge(jj[jj.arm=='B'],on=['id','decode'],suffixes=('_a','_b'),validate='1:1')
        v=pd.DataFrame(dict(series=s,id=w.id,decode=w.decode,out=w.out_a))
        for key,i0,i1 in [('worker_first','first_item','submit'),('client_first','client_first','submit'),
                      ('worker_gen','last_item','first_item'),('client_gen','client_last','client_first'),
                      ('firstlag','client_first','first_item'),('endlag','client_last','last_item'),
                      ('worker_after','first_item','ready')]:
            A=(w[i0+'_ns_a']-w[i1+'_ns_a'])/1e6;B=(w[i0+'_ns_b']-w[i1+'_ns_b'])/1e6
            v[key+'_a']=A;v[key+'_b']=B;v[key+'_diff']=B-A
        assert np.allclose(v.client_first_diff,v.worker_first_diff+v.firstlag_diff)
        assert np.allclose(v.client_gen_diff,v.worker_gen_diff+v.endlag_diff-v.firstlag_diff)
        assert np.isclose(v.client_gen_diff.sum(),(val.gap_b-val.gap_a).sum())
        assert np.isclose(v.worker_gen_diff.sum(),(val.sample_b-val.sample_a).sum())
        main.append(dict(series=s,n=len(w),output=w.out_a.sum(),**v.drop(columns=['series','decode','out','id']).mean().to_dict()))
        common.append(v)
    write(main,out,'inflight_bandwidth')
    write(pd.concat(common,ignore_index=True),out,'inflight_common')
    write(by_step,out,'inflight_size')
    print(pd.DataFrame(by_step).round(3).to_string(index=False))
def main(out):
    t=pd.read_csv(out/'inflight_items.csv.gz')
    j=pd.read_csv(out/'inflight_jobs.csv')
    g=t.groupby(J)
    t['sample']=g.sample_ns.diff()/1e6
    t['gap']=g.client_ns.diff()/1e6
    t['delta']=t.gap-t['sample']
    bandwidth(t,j,out)
    controls(t,j,out)
if __name__=='__main__':main(Path(sys.argv[1]))
