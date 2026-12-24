"""Independent comparison, absolute event brackets and final-request reversal.
Inputs are the deidentified event table and 32K arm totals of decomp_audit.py.
No assumption of IID requests or equal input identities across rates.
"""
from pathlib import Path
import sys
import numpy as np, pandas as pd
from audit import write

def load(out):
    x=pd.read_csv(out/'decomp_32k.csv')
    x['post_ms']=x.post*1e3
    x['t_complete']=x.finish-x.plan
    x['t_first']=x.first_hi-x.plan
    x['t_lower']=x.first_lo-x.plan
    return {(i,r,n):z.reset_index(drop=True) for (i,r,n),z in x.groupby(['arch','rps','replicate'])}

def pairs(a,b,ids):
    assert a.plan.equals(b.plan) and a.out.equals(b.out) and a.case.equals(b.case)
    assert a.ok.all() and b.ok.all()
    # Signed absolute differences in finish and first event time (later minus earlier).
    v=pd.DataFrame(dict(**ids,pos=a.pos,eligible=a.plan>=120,scheduled=a.plan,a_first_lo=a.first_lo,a_first_hi=a.first_hi,
       b_first_lo=b.first_lo,b_first_hi=b.first_hi,chars_same=a.chars==b.chars,a_finish=a.finish,b_finish=b.finish,
       a_post=a.post,b_post=b.post,first_gap_floor=b.first_lo-a.first_hi,finish_delta=b.finish-a.finish,
       e_delta=b.e-a.e,first_delta=b.tt-a.tt,post_delta=b.post-a.post,
       a_until_next=a.start.shift(-1)-a.first_hi,a_until_next_hi=a.start.shift(-1)-a.first_lo,a_after_next=a.finish-a.first_hi.shift(-1),
       b_until_next=b.start.shift(-1)-b.first_hi,b_until_next_hi=b.start.shift(-1)-b.first_lo,b_after_next=b.finish-b.first_lo.shift(-1),
       a_complete_by_rank=a.finish.cummax(),b_complete_by_rank=b.finish.cummax()))
    assert min(v.first_gap_floor)>0
    assert np.allclose(v.first_delta+v.post_delta,v.e_delta,atol=5e-8)
    return v

def count_window(x):
    a=x[x.ok]
    return dict(n=len(x),ok=len(a),earliest=a.t_lower.min(),latest=a.t_first.max(),
        mean_ttft=a.tt.mean(),mean_e=a.e.mean(),min_e=a.e.min(),max_e=a.e.max(),max_e_plan=a.t_complete.max(),
        min_post=a.post.min(),max_post=a.post.max(),median_post=a.post.median(),
        max_avg_ms=a.avg_ms.max(),min_avg_ms=a.avg_ms.min(),pass_original=((a.tt<=15)&(a.e<=60)).sum(),
        pass_step_proxy=((a.t_first<=3)&(a.post<=1.55)).sum(),
        pass_step_proxy_easy=((a.t_lower<=3.6)&(a.post<=2.50)).sum(),
        pass_task=((a.t_first<=3)&(a.t_complete<=4.1)).sum(),
        pass_task_easy=((a.t_lower<=3.6)&(a.t_complete<=4.19)).sum())

def main(out):
    runs=load(out);regions=[];bounds=[];summary=[];data=[]
    for (k,r,n),q in runs.items():
        assert len(q)==round(300*r)
        sel=q[q.plan>=120]
        assert len(sel)==round(180*r)
        for name,t in [('stable',sel),('all',q),('except_last',sel.iloc[:-1]),('last',sel.iloc[-1:])]:
            regions.append(dict(arch=k,rps=r,repeat=n,cohort=name,**count_window(t)))
        for i in range(len(q)-1):
            a,b=q.iloc[i],q.iloc[i+1]
            if not (a.ok and b.ok):continue
            bounds.append(dict(arch=k,rps=r,repeat=n,pos=i,steady=a.plan>=120,
                after_own_first=b.start-a.first_hi,after_own_first_hi=b.start-a.first_lo,overlaps=a.finish-b.start,after_next_first=a.finish-b.first_hi,after_next_first_hi=a.finish-b.first_lo,
                before_next_first=b.first_lo-a.finish,first_ahead=b.first_lo-a.first_hi,post=a.post))
    for h in [1,2,3]:
        for r in [.05,.1,.4]:
            v=pairs(runs['C',r,h],runs['D',r,h],dict(rps=r,repeat=h))
            data.append(v)
            if r==.4:
                # Robust to all the unknown time before/after the timer in the request wrapper.
                for y in [v.finish_delta,v.e_delta,v.b_complete_by_rank-v.a_complete_by_rank]:
                    assert np.where(y>=0)[0].tolist()==[0,1,119]
                assert np.all((v.a_until_next[:-1]>0)&(v.a_after_next[:-1]>0))
                assert (v.b_after_next[:-1]<0).all()
                assert np.all(v.a_post[:-1]>2.6) and v.a_post.iloc[-1]<1.30
            for tag,f in [('all',v),('stable',v[v.eligible]),('without_next',v.tail(1)),('steady_with_next',v[v.eligible].iloc[:-1])]:
                summary.append(dict(rps=r,repeat=h,group=tag,jobs=len(f),D_first_earlier=(f.first_delta<0).sum(),
                   D_finish_earlier=(f.finish_delta<0).sum(),D_e_earlier=(f.e_delta<0).sum(),
                   D_prefix_earlier=(f.b_complete_by_rank<f.a_complete_by_rank).sum(),
                   D_later_mean_tt=f.first_delta.mean(),D_later_mean_post=f.post_delta.mean(),
                   D_later_mean_e=f.e_delta.mean(),D_sum_later_end=f.finish_delta.sum(),
                   D_max_later_end=f.finish_delta.max(),C_post_min=f.a_post.min(),C_post_max=f.a_post.max(),
                   C_min_after_next=f.a_after_next.min(),C_max_after_next=f.a_after_next.max()))
    u=pd.concat([v for v in runs.values() if v.arch.iat[0]=='C'],ignore_index=True)
    cross=u[u.rps==.4].merge(u[u.rps!=.4],on='case',suffixes=('_ref','_other'))
    keep=['case','replicate','pos','rps','chars','tt','post','e','input','out','plan']
    cross=cross[['case']+[k+x for x in ['_ref','_other'] for k in keep[1:]]].copy()
    assert (cross.input_ref==cross.input_other).all()
    assert ((cross.out_ref==32)&(cross.out_other==32)).all()
    cross['first_diff']=cross.tt_ref-cross.tt_other
    cross['post_diff']=cross.post_ref-cross.post_other
    cross['char_match']=cross.chars_ref==cross.chars_other
    slow=cross[cross.rps_other<.4]
    print('common cases with low rate',len(slow),slow.case.nunique(),int(slow.char_match.sum()),slow.post_diff.agg(['min','max']),abs(slow.first_diff).max())
    write(cross,out,'decomp_rates')
    t=pd.DataFrame(regions)
    z=t[(t.cohort=='stable')&(t.rps==.4)]
    assert (z[z.arch=='D'].pass_step_proxy==72).all()
    assert (z[z.arch=='C'].pass_step_proxy_easy==1).all()
    assert (z[~z.arch.isin(['C','D'])].pass_step_proxy_easy==0).all()
    assert (z[z.arch=='D'].pass_task>=71).all()
    assert (z[z.arch=='C'].pass_task_easy<=68).all()
    print(z[['arch','repeat','ok','earliest','latest','max_post','pass_step_proxy','pass_task','pass_task_easy']].to_string(index=False))
    print(pd.DataFrame(summary).query('rps==0.4 and group=="stable"').to_string(index=False))
    x=pd.DataFrame(bounds)
    print(x[(x.rps==.4)&(x.arch=='C')][['after_own_first','overlaps','after_next_first','post']].describe().to_string())
    write(x,out,'decomp_overlap')
    write(t,out,'decomp_targets')
    write(summary,out,'decomp_pairs')
    write(pd.concat(data,ignore_index=True),out,'decomp_progress')
if __name__=='__main__':main(Path(sys.argv[1]))
