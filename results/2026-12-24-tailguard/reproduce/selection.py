"""Composition, fixed-work and censoring checks. All observed series remain distinct."""
from audit import *

def main():
    base,out=map(Path,sys.argv[1:3])
    done=pd.read_csv(out/'joined.csv')
    plan=pd.read_csv(out/'plan.csv').set_index('id')
    by_group=[];fixed=[];bounds=[];sessions=[];itls=[];starts=[];seeds=[]
    for s,root in [('pilot',base),('diag',base/'diagnosis')]:
        df=done[done.series==s].copy()
        A,B=(set(df.loc[df.arm==k,'id']) for k in 'AB')
        same=A&B
        df['turn']=df.id.map(plan.turn)
        df['pos']=df.turn-df.id.map(plan['first'])+1
        df['same']=df.id.isin(same)
        df['draw_s']=df.tpot_ms*(df.output-1)/1000
        df['rest_s']=df.end_s-df.start_s-df.p_s-df.kv_s-df.draw_s
        df['joint_tail']=False
        raw={};errors=set();inf=[]
        for k in 'AB':
            rows0=list(rows(root/k/'client.jsonl.gz'))
            start,=[e['window_start'] for e in rows0 if 'window_start' in e]
            raw[k]={r['id']:r for r in rows0 if 'start' in r and not r['id'].startswith('warm-')}
            g=df[df.arm==k].copy()
            warm={r['id'][5:].rsplit('-',1)[0]:r for r in rows0 if r.get('id','').startswith('warm-')}
            assert len(warm)==32
            seeds.append(dict(series=s,arm=k,n=len(warm),first_to_window_s=(start-min(r['start'] for r in warm.values()))/NS,
                         tokens=sum(len(r['tokens']) for r in warm.values()),prompt=sum(r['input_tokens'] for r in warm.values())))
            for rid,r in raw[k].items():
                session=plan.loc[rid,'session'];prev=warm[session]
                if plan.loc[rid,'turn']!=plan.loc[rid,'first']:continue
                prior=(prev['end']-start)/NS;gap=plan.loc[rid,'tool_gap_s'];at=(r['start']-start)/NS
                starts.append(dict(series=s,arm=k,id=rid,session=session,warm_end=prior,gap_s=gap,release=max(0,prior+gap),
                                   start=at,diff=at-max(0,prior+gap),state=r['state']))
            cens=[];failed=0;em=[];it=[];itu=[]
            for rid,r in raw[k].items():
                if r['state']=='failed':
                    errors.add(plan.loc[rid,'session'])
                    failed+=1
                    em.append((r['end']-start)/NS)
                    continue
                if r['state']!='done':
                    assert not r['tokens']
                    cens.append(420-(r['start']-start)/NS)
                else:
                    delta=np.diff(r['tokens'])/1e6
                    it.extend(delta.tolist())
                    if rid in same:itu.extend(delta.tolist())
            inf+=em
            for label,r in [('completed',it),('paired',itu)]:
                y=g[g.same] if label=='paired' else g
                assert len(r)==sum(y.output-1)
                itls.append(dict(series=s,arm=k,cohort=label,n=len(y),intervals=len(r),mean=np.mean(r),
                      p50=np.quantile(r,.5),p90=np.quantile(r,.9),p99=np.quantile(r,.99),p999=np.quantile(r,.999),
                      gt50=sum(i>50 for i in r),gt100=sum(i>100 for i in r),gt500=sum(i>500 for i in r),
                      req_mean_ms=y.tpot_ms.mean(),req_p90_ms=y.tpot_ms.quantile(.9),req_p99_ms=y.tpot_ms.quantile(.99)))
            for group,v in [('all_completed',g),('shared',g[g.same]),('exclusive',g[~g.same])]:
                by_group.append(dict(series=s,arm=k,group=group,n=len(v),sessions=v.session.nunique(),
                          tokens=v.output.sum(),median_start=v.start_s.median(),ttft_mean=v.ttft_s.mean(),
                          ttft_median=v.ttft_s.median(),ttft_p90=v.ttft_s.quantile(.9),ttft_p99=v.ttft_s.quantile(.99),
                          n_tail=(v.ttft_s>=g.ttft_s.quantile(.9)).sum(),n_late=(v.start_s>=250).sum()))
            for rule,extras in [('completed',[]),('censored_lower',cens),('unserved_lower',cens+[0]*failed),
                                ('incl_failures_as_loss',cens+[np.inf]*failed),('unserved_worst',[np.inf]*(failed+len(cens)))]:
                w=sorted(g.ttft_s.tolist()+extras)
                bounds.append(dict(series=s,arm=k,policy=rule,n=len(w),failed=failed,censored=len(cens),
                     min_wait=min(cens,default=None),**{f'p{pct}':w[math.ceil(len(w)*pct/100)-1] for pct in (50,75,90,95,99)},
                     **{f'above{t}':sum(r>t for r in w) for t in (30,45,60,100)}))
        u,v=(df[(df.arm==k)&df.same].set_index('id').sort_index() for k in 'AB')
        assert u.index.equals(v.index) and (u.output==v.output).all() and (u.wire_B==v.wire_B).all()
        first_error=min(inf,default=420)
        grp=[('common',u.index),('both_done_pre_first_error',u.index[(u.end_s<first_error)&(v.end_s<first_error)]),
             ('no_failed_session',u.index[~u.session.isin(errors)])]
        for n in range(1,21):
            valid=u[u.pos==n].session
            if not len(valid):break
            grp.append(('pos'+str(n),u.index[(u.pos<=n)&u.session.isin(valid)]))
        for part,sel in grp:
            if not len(sel):continue
            x,y=u.loc[sel],v.loc[sel]
            for g in [x,y]:
                assert (g.groupby('session').pos.max()==g.groupby('session').size()).all()
            af,bf=x.end_s.max(),y.end_s.max()
            end_a,end_b=x.groupby('session').end_s.max(),y.groupby('session').end_s.max()
            delta=end_b-end_a
            fixed.append(dict(series=s,group=part,n=len(x),sessions=len(end_a),tokens=x.output.sum(),
                a_last=af,b_last=bf,monitor_tps_A=x.output.sum()/af,monitor_tps_B=x.output.sum()/bf,change=af/bf-1,
                median_end_diff=delta.median(),mean_end_diff=delta.mean(),positive=(delta>0).sum(),
                p_mean_delta=(y.p_s-x.p_s).mean(),kv_mean_delta=(y.kv_s-x.kv_s).mean(),
                post_first_delta=(y.draw_s-x.draw_s).mean(),tail_a=x.end_s.idxmax(),tail_b=y.end_s.idxmax(),
                background_a=(df[(df.arm=='A')&(df.start_s<af)&~df.id.isin(sel)]).shape[0],
                background_b=(df[(df.arm=='B')&(df.start_s<bf)&~df.id.isin(sel)]).shape[0]))
            if part=='common':
                for session,dx in x.groupby('session'):
                    dy=y.loc[dx.index]
                    time={j:dy[j].sum()-dx[j].sum() for j in ['p_s','kv_s','draw_s','rest_s']}
                    sessions.append(dict(series=s,session=session,n=len(dx),tokens=dx.output.sum(),failed_session=session in errors,
                             a_end=end_a[session],b_end=end_b[session],end_diff=delta[session],gap_diff=delta[session]-sum(time.values()),**time))
    for records,file in [(by_group,'composition'),(fixed,'follow_prefix'),(bounds,'censor'),(sessions,'follow_sessions'),(itls,'spacing'),(starts,'entry'),(seeds,'preparation')]:
        write(records,out,file)

if __name__=='__main__':main()