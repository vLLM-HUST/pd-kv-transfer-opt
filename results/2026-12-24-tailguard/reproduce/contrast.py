"""Observable deltas, payload budgets, fixed-event RLD proxy and interval demand tests.
python -B contrast.py SNAPSHOT/tailguard-tcp-pilot-1p2d OUT
No fitted wall time or deployment-speed estimates. All timing used for demand
intervals is on the same D host. No sum over overlapping resource envelopes.
"""
from pathlib import Path
import sys, json, math
import numpy as np
import pandas as pd
from audit import write,rows,STATE,ATT
from scipy.stats import spearmanr

def metrics(q,x,label):
    assert len(q)>0
    r=dict(group=label,n=len(q),sessions=q.session.nunique(),output=q.output.sum(),actual_bytes=q.wire_B.sum(),
           state_fraction=len(q)*STATE/q.wire_B.sum(),one_page=(q.wire_B==STATE+2*ATT).sum(),
           hit_weighted=q.p_hit.sum()/q.prompt.sum(),hit_mean=q.p_ratio.mean(),
           high95=(q.p_ratio>=.95).sum(),high90=(q.p_ratio>=.90).sum(),
           out_lt100=(q.output<100).sum(),out_mean=q.output.mean(),
           mean_rate_over_arm_s=(q.wire_B.sum()*8e-9)/x.elapsed_s,
           # Valid for a fixed cohort and unchanged bytes under a hard payload cap.
           ideal_seconds_1G=q.wire_B.sum()/125e6,tps_cap_1G=q.output.sum()*125e6/q.wire_B.sum(),
           tps_cap_0876=q.output.sum()*.876*125e6/q.wire_B.sum(),
           demand_100tps=q.wire_B.sum()/q.output.sum()*8e-7,
           full_bytes=q.full_B.sum(),post_bytes_ratio=q.wire_B.sum()/q.full_B.sum())
    for c in ['p_s','kv_s','tcp_s','transfer_queue_s','p_runner_s','ttft_s','wire_B','start_s','tpot_ms','output',
              'p_work','hold_s','blocks','snapshot_s','snapshot_to_release_s','first_get_s','last_get_s','blocked_rank_gap_s']:
        if q[c].notna().sum()==0:continue
        r[c+'_mean']=q[c].mean()
        for t in [.5,.9,.95,.99]:r[c+'_q'+str(round(100*t))]=q[c].quantile(t)
    if q.blocks.notna().all() and q.wire_B.nunique()>1 and q.blocks.nunique()>1:
        r['rho_blocks_bytes']=spearmanr(q.wire_B,q.blocks).statistic
        r['rho_prompt_blocks']=spearmanr(q.prompt,q.blocks).statistic
    if q.blocks.notna().all():
        u=q[q.wire_B==STATE+2*ATT]
        r.update(min_blocks=u.blocks.min(),max_blocks=u.blocks.max(),one_B_s=(u.hold_s*u.blocks).sum(),
            all_B_s=(q.hold_s*q.blocks).sum(),post_snapshot_B_s=(q.snapshot_to_release_s*q.blocks).sum())
    return r

def rld(y,s,a):
    """Frozen P HTTP times, D-side clocks. Masks deliberately expose ex-post information."""
    ans=[]
    y=y.sort_values(['start_s','id']).reset_index(drop=True)
    tt=y.ttft_s
    p=y.p_s
    tail=tt>=tt.quantile(.9)
    for frac in [0,.1,.2,.3,.5,1]:
        for policy,field,asc in [('prefix','p_ratio',True),('wire','wire_B',False),
                                ('realized_kv','kv_s',False),('realized_ttft','ttft_s',False),
                                ('realized_gap','post_p',False),('queue_time','p_s',False)]:
            if frac in (0,1) and policy!='prefix':continue
            n=int(len(y)*frac)
            indices=y.sort_values([field,'start_s','id'],ascending=[asc,True,True]).index[:n]
            v=y.loc[indices]
            t=tt.copy()
            t.loc[indices]=p.loc[indices]
            z=dict(series=s,arm=a,rule=policy,quota=frac,n=len(y),chosen=n,tail_n=int(tail.sum()),
                   tail_chosen=int(tail.loc[indices].sum()),chosen_B=v.wire_B.sum(),all_B=y.wire_B.sum(),
                   chosen_tokens=v.output.sum(),all_tokens=y.output.sum(),mean_orig=tt.mean(),mean_ideal=t.mean(),
                   orig90=tt.quantile(.9),orig99=tt.quantile(.99),ideal90=t.quantile(.9),ideal99=t.quantile(.99),
                   chosen_crit_threshold=v[field].iloc[-1] if n else None)
            for ms in [10,20,30,50]:
                # First eager token is assumed available at P response, with a constant
                # cadence until D has finished both ranks. No new inference is modeled.
                need=1+np.floor(1000*v.relay_interval_s/ms)
                z['coverage_tokens_'+str(ms)]=np.minimum(v.output,need).sum()
                z['finished_before_handoff_'+str(ms)]=(v.output<=need).sum()
            ans.append(z)
    return ans

def critical(y,field,budget,kind):
    """Maximum excess service time and maximum demand/capacity over all intervals.
    For each release lower endpoint a and due upper endpoint b, only jobs with the
    whole [r_i,d_i] inside [a,b] count. peak density and largest excess need not match."""
    r=y[kind].to_numpy()
    e=y.first_at.to_numpy()
    work=y[field].to_numpy(dtype=np.float64)/(budget*125e6)
    assert (r<e).all() and (work>=0).all()
    out={}
    order=np.argsort(e)
    for i in np.unique(r):
        idx=order[r[order]>=i]
        t=e[idx]-i
        w=work[idx].cumsum()
        for what,score in [('peak',w/t),('excess',w-t)]:
            k=int(np.argmax(score))
            if what in out and score[k]<=out[what]['score']:continue
            out[what]=dict(score=score[k],r_s=i,d_s=e[idx[k]],length_s=t[k],need_s=w[k],
                     demand_Gbps=w[k]*budget/t[k],excess_s=w[k]-t[k],n=k+1,
                     ids='|'.join(y.id.iloc[idx[:k+1]]))
    return out

def demand(v,s,a):
    data=[]
    for cohort,y in [('all',v),('paired',v[v.shared]),('later',v[v['first']!=v.turn]),
                     ('after60',v[v.start_s>60]),('after60_paired',v[(v.start_s>60)&v.shared])]:
        for speed in [1,.9,.8]:
            for key in ['wire_B','wire_history','wire_byte','slice_last','slice_range','state_only','att_only']:
                for rel in ['start_s','p_end','queue_at']:
                    if speed!=1 and (cohort not in ['all','paired'] or key not in ['wire_B','wire_history','wire_byte']):continue
                    if key in ('state_only','att_only','slice_last','slice_range') and cohort!='all':continue
                    both=critical(y,key,speed,rel)
                    for which,q in both.items():
                        data.append(dict(series=s,arm=a,cohort=cohort,jobs=len(y),gbps=speed,kind=key,
                                         release=rel,test=which,total_B=y[key].sum(),**q))
    return data

def paired(d,s):
    u=d[(d.series==s)&(d.arm=='A')].set_index('id')
    v=d[(d.series==s)&(d.arm=='B')].set_index('id')
    ix=u.index.intersection(v.index)
    assert len(ix)==(216 if s=='pilot' else 122)
    u,v=u.loc[ix],v.loc[ix]
    for k in ['decode','session','prompt','output','wire_B']:assert (u[k]==v[k]).all()
    def before(q):
        return q.assign(other=q.d_q_s+q.post_kv_s)
    u=before(u);v=before(v)
    names=['ttft_s','p_s','kv_s','other','d_q_s','post_kv_s','tpot_ms','transfer_queue_s','tcp_s','p_runner_s',
           'wire_B','prompt','output','p_work','p_hit','p_first_work','blocks','snapshot_s','snapshot_to_release_s',
           'hold_s','send_to_release_s','in_flight_s','last_get_s','first_get_s','blocked_rank_gap_s']
    out=[]
    for j,(part,mask) in enumerate([('paired',u.prompt>0),('first',u.turn==u['first']),
                               ('later',u.turn!=u['first']),('common_onepage',u.wire_B==STATE+2*ATT),
                               ('same_hits',u.p_hit==v.p_hit),('stables',u.stable),
                               ('before_both_faults', (u.end_s<(106.45 if s=='diag' else 163))&
                                                      (v.end_s<(35.82 if s=='diag' else 163)))]):
        ua,va=u[mask],v[mask]
        if not len(ua):continue
        groups=ua.session.to_numpy()
        uniq=np.unique(groups)
        rng=np.random.default_rng(20261223+j)
        samp=rng.integers(len(uniq),size=(5000,len(uniq)))
        for name in names:
            if not ua[name].notna().all():continue
            g=va[name]-ua[name]
            vals=g.groupby(ua.session).agg(['sum','size']).to_numpy()
            mix=vals[samp].sum(axis=1)
            ratios=mix[:,0]/mix[:,1]
            z=dict(series=s,group=part,field=name,n=len(g),sessions=len(uniq),meanA=ua[name].mean(),
                meanB=va[name].mean(),delta=g.mean(),p50_delta=g.median(),p90_delta=g.quantile(.9),
                q90_A=ua[name].quantile(.9),q90_B=va[name].quantile(.9),
                n_plus=int((g>0).sum()),n_minus=int((g<0).sum()),equal_session=g.groupby(ua.session).mean().mean(),
                composition025=np.quantile(ratios,.025),composition975=np.quantile(ratios,.975))
            out.append(z)
    return out


def test_critical():
    # Exact enumeration on small fixtures. Duplicated times and an empty-byte job.
    for seed in range(24):
        rng=np.random.default_rng(seed)
        a=rng.integers(0,5,size=9)
        b=a+rng.integers(1,6,size=9)
        w=rng.integers(0,4,size=9)
        df=pd.DataFrame(dict(release=a,first_at=b,B=w*125000000,id=[str(i) for i in range(len(w))]))
        g=critical(df,'B',1,'release')
        found=[]
        for i in set(a):
            for j in set(b):
                mask=(a>=i)&(b<=j)
                if j>i and mask.any():found.append((w[mask].sum()/(j-i),w[mask].sum()-(j-i)))
        assert g['peak']['score']==max(x[0] for x in found)
        assert g['excess']['score']==max(x[1] for x in found)

def main():
    test_critical()
    root,out=map(Path,sys.argv[1:3])
    df=pd.read_csv(out/'joined.csv')
    actual=pd.read_csv(out/'actual.csv')
    plan=pd.read_csv(out/'plan.csv')
    d=df.merge(plan[['id','turn','first','stable','wire','wire_history','wire_byte','one_grid','exact','base','W','ideal']],on='id',validate='m:1')
    d['first_at']=d.start_s+d.ttft_s
    d['p_end']=d.start_s+d.p_s
    d['queue_at']=d.p_end+d.d_q_s
    d['post_p']=d.ttft_s-d.p_s
    d['slice_last']=d.one_grid
    d['slice_range']=STATE+20480*d.ideal
    d['state_only']=STATE
    d['att_only']=d.wire_B-STATE
    d['shared']=d.groupby(['series','id']).id.transform('size')==2
    assert (d.wire_B==d.wire).all() and (d.wire_byte<=d.slice_last).all() and (d.slice_last<=d.wire_B).all()
    r=[];b=[];c=[];tail=[];blocks=[]
    for s in ('pilot','diag'):
        r.extend(paired(d,s))
        for a in 'AB':
            y=d[(d.series==s)&(d.arm==a)].copy()
            x,=actual[(actual.series==s)&(actual.arm==a)].itertuples()
            for label,q in [('all',y),('paired',y[y.shared]),('first',y[y.turn==y['first']]),
                            ('later',y[y.turn!=y['first']]),('p95hit',y[y.p_ratio>=.95]),
                            ('tail10',y[y.ttft_s>=y.ttft_s.quantile(.9)]),('tail01',y[y.ttft_s>=y.ttft_s.quantile(.99)])]:
                b.append(dict(series=s,arm=a,**metrics(q,x,label)))
            tail.extend(rld(y,s,a))
            c.extend(demand(y,s,a))
            for sample,z in [('all',y),('common',y[y.shared])]:
                for kind in ['wire_B','wire_history','wire_byte','slice_last','slice_range','state_only','att_only']:
                    size=z[kind].sum()
                    blocks.append(dict(series=s,arm=a,sample=sample,path=kind,n=len(z),tokens=z.output.sum(),
                      B=size,seconds_at_1G=size/125e6,load_at_1G=size/125e6/x.elapsed_s if sample=='all' else None,
                      cap_1G=z.output.sum()*125e6/size,required_Gbps_100tps=100*8e-9*size/z.output.sum()))
    for tab,name in [(r,'pair_deltas'),(b,'cohorts'),(tail,'relay_proxy'),(c,'demand'),(blocks,'network_budget')]:
        write(tab,out,name)
    r=pd.DataFrame(r)
    print(r[(r.group=='paired')&r.field.isin(['ttft_s','p_s','kv_s','tcp_s','other','snapshot_s','snapshot_to_release_s'])].round(4).to_string(index=False))
    t=pd.DataFrame(c)
    v=t[(t.gbps==1)&(t.test=='excess')&(t.kind.isin(['wire_B','wire_history','wire_byte']))&
        t.release.isin(['start_s','queue_at'])&(t.cohort=='all')]
    print(v[['series','arm','kind','release','excess_s','r_s','d_s','n','need_s','total_B']].round(4).to_string(index=False))
    assert (v[(v.arm=='B')&(v.kind=='wire_B')].excess_s<=.001).all()

if __name__=='__main__':main()
