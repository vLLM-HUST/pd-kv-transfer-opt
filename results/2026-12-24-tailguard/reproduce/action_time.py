"""When is a tool action complete? Observe original D-side streams and count
necessary work under a frozen D-ready time. No new tool calls or model outputs.
"""
from pathlib import Path
import json,gzip,sys,itertools,math
import numpy as np
import pandas as pd
from audit import rows,write,STATE,ATT,PAGE
NS=10**9

def samples(src,out):
    b=pd.read_csv(out/'action_boundaries.csv').rename(columns={'calls':'ncall'})
    t=pd.read_csv(out/'plan.csv')
    w=t.merge(b,on=['id','session','turn'],validate='1:1')
    assert len(w)==1661 and w.in_plan.eq(1).all()
    assert w.target_tokens.eq(w.output).all()
    assert w.generated_submit.eq(w.submitted).all() and (w.successor==~w.end).all()
    gap=w.groupby('session').tool_gap_s.shift(-1)
    assert np.allclose(w.next_gap[~w.end],gap[~w.end],atol=1e-6,rtol=1e-6)
    assert b.reason.eq(0).all() and b.newline.eq(1).all() and b.blank_tokens.eq(3).all()
    assert b.ncall.eq(b.action).all() and b.ncall.isin([0,1]).all()
    valid=w[w.ncall==1]
    assert valid.call_end.eq(valid.output-1).all() and valid.param_end.eq(valid.output-7).all()
    assert valid.function_end.eq(valid.output-3).all()
    assert valid.first_nonblank.eq(4).all()
    prelude=[]
    for label,x in [('all',b),('plan',w),('plan_no_stop',w[w.submitted==0]),('plan_live',w[w.seen])]+list(w.groupby('origin'))+list(w.groupby('tool')):
        z=x[x.ncall==1]
        prelude.append(dict(cohort=label,n=len(x),output=x.output.sum(),tools=len(z),preface=z.prose.sum(),
            only_markup=len(z)-z.prose.sum(),text_only=((x.action==0)&(x.prose==1)).sum(),
            empty=((x.action==0)&(x.prose==0)).sum(),tool_output=z.output.sum(),through_name=z.name_end.sum(),
            through_last_parameter=z.param_end.sum(),through_close=z.call_end.sum(),
            median_output=z.output.median(),gap_sum=z.next_gap.sum(),gap_median=z.next_gap.median()))
    write(prelude,out,'action_mix')
    u=pd.read_csv(out/'stream_jobs.csv')
    y=u.merge(w[['id','session','turn','ncall','prose','tool','output','param_end','call_end','name_end','first_nonblank',
        'call_open','function_end','next_gap','wire_byte','exact','end','wire_history']],on='id',validate='m:1')
    assert len(y)==816 and y.L.eq(y.output).all() and y.end.eq(False).all()
    samples=[]
    for (series,arm),z in y.groupby(['series','arm']):
        rec={r['id']:r for r in rows((src if series=='pilot' else src/'diagnosis')/arm/'client.jsonl.gz') if 'start' in r}
        for r in z.itertuples():
            request=rec[r.id]
            T=np.array(request['tokens'],dtype=np.int64)-request['start']
            end=request['end']-request['start']
            assert T[0]==r.d and request['p_end']-request['start']==r.p and len(T)==r.L and end>=T[-1]
            nxt=r.session+'-'+str(r.turn+1)
            row=dict(series=series,arm=arm,id=r.id,end_s=end/NS,stop_s=T[-1]/NS,following=int(nxt in rec),
                     more_ok=int(nxt in rec and rec[nxt]['state']=='done'),gap_real=np.nan)
            if nxt in rec:
                row.update(gap_real=(rec[nxt]['start']-request['end'])/NS)
                assert row['gap_real']>=r.next_gap-.002
            for name in ['first_nonblank','call_open','name_end','param_end','function_end','call_end']:
                k=getattr(r,name);t=T[k-1] if k>0 else np.nan
                row[name+'_s']=t/NS
                row[name+'_tail_ms']=(end-t)/1e6
                row[name+'_lag_ms']=(t-T[0])/1e6
                row[name+'_overlap_ms']=min((end-t)/1e6,r.next_gap*1000)
            samples.append(row)
    y=y.merge(pd.DataFrame(samples),on=['series','arm','id'],validate='1:1')
    write(y,out,'action_jobs')
    return y

def timings(x):
    g=x[x.ncall==1]
    rec=dict(n=len(x),out=x.output.sum(),n_call=len(g),n_prose=g.prose.sum(),n_plain=(g.prose==0).sum(),
             ngap=g.next_gap.sum(),tool_out=g.output.sum(),through_name=g.name_end.sum(),
             through_param=g.param_end.sum(),through_close=g.call_end.sum(),
             n_next=g.following.sum(),n_next_ok=g.more_ok.sum())
    for k in ['d','p','end_s','stop_s']:
        a=g[k]/(NS if k in ['d','p'] else 1)
        for q in [50,90,99]:rec[k+str(q)]=a.quantile(q/100)
    for k in ['first_nonblank','call_open','name_end','param_end','function_end','call_end']:
        a=g[k+'_s'];lead=g[k+'_tail_ms'];ny=g[g.more_ok==1]
        d=g[k+'_lag_ms']
        rec[k+'_n']=a.notna().sum()
        rec[k+'_mean']=a.mean()
        rec[k+'_tail_mean_ms']=lead.mean()
        rec[k+'_tail_sum_s']=lead.sum()/1000
        rec[k+'_overlap_live_s']=ny[k+'_overlap_ms'].sum()/1000
        rec[k+'_full_hidden_live']=(ny[k+'_tail_ms']>=ny.next_gap*1000).sum()
        for q in [50,90,99]:
            rec[k+'_'+str(q)]=a.quantile(q/100)
            rec[k+'_tail_ms_'+str(q)]=lead.quantile(q/100)
            rec[k+'_lag_ms_'+str(q)]=d.quantile(q/100)
    rec.update(time_live_s=ny.end_s.sum(),gap_live_s=ny.next_gap.sum(),
               overhead_live_s=(ny.gap_real-ny.next_gap).sum(),
               max_overhead_live_s=(ny.gap_real-ny.next_gap).max())
    return rec

def counts(g):
    # Before the main D is available, a prefix of k positions costs k-1
    # incremental tokens. Only token 1 is free. This is not a relay simulator.
    o=int(g.output.sum())
    v=g[g.ncall==1]
    for k in ['first_nonblank','name_end','param_end','function_end','call_end','output']:
        m=v[k].to_numpy()-1
        assert (m>=0).all()
        first=np.sort(m)
        for rate in [.01,.062,.10,.25,.5]:
            bud=math.floor(o*rate)
            for name,z in [('all',v),('low',v[v.low]),('prose',v[v.prose==1]),('plain',v[v.prose==0])]:
                w=np.sort(z[k].to_numpy()-1)
                if len(w)==0:continue
                yield dict(group=name,target=k,o=o,fraction=rate,budget=bud,n=len(z),
                    upper_bound=(w.cumsum()<=bud).sum(),required=int(w.sum()),
                    min90=w[:math.ceil(.9*len(w))].sum(),min50=w[:math.ceil(.5*len(w))].sum(),
                    frac90=w[:math.ceil(.9*len(w))].sum()/o)

def completion(g,rate):
    # Different preparation assumptions. Clock is re-anchored once per ID. No feedback.
    v=g[g.ncall==1].copy()
    assert v.wire.min()>=106332160
    for name,u in [('frozen',(v.ready-v.p)*1e-9),('alone',v.wire*8e-9/rate),
            ('exact',v.wire_byte*8e-9/rate),('state',v.wire_byte.clip(upper=STATE)*8e-9/rate)]:
        for setup in [0,.1,.5]:
            for ms in [10,15,20,22.5,25,30,40,50]:
                budget=(u-setup)*1000
                f=(v.output-1)*ms<budget
                pa=(v.param_end-1)*ms<budget
                h=(v.name_end-1)*ms<budget
                cl=(v.call_end-1)*ms<budget
                assert ((~f|cl)&(~cl|pa)&(~pa|h)).all()
                for tag,ix in [('all',pd.Series(True,index=v.index)),('low',v.low)]:
                    z=v[ix]
                    yield dict(mode=name,setup_s=setup,period_ms=ms,group=tag,n=len(z),n_all=len(g),out=g.output.sum(),
                        name_before=(h&ix).sum(),param_before=(pa&ix).sum(),close_before=(cl&ix).sum(),stop_before=(f&ix).sum(),
                        share_full=(f&ix).sum()/len(z),full_output=v.loc[f&ix,'output'].sum(),
                        share_o=v.loc[f&ix,'output'].sum()/g.output.sum(),
                        budget_o=(v.loc[f&ix,'output']-1).sum()/g.output.sum(),
                        full_wire=v.loc[f&ix,'wire'].sum(),share_wire=v.loc[f&ix,'wire'].sum()/g.wire.sum())
def main(src,out):
    x=samples(src,out)
    a=[];b=[];c=[]
    for (s,j),g in x.groupby(['series','arm']):
        a.append(dict(series=s,arm=j,**timings(g)))
        b.extend(dict(series=s,arm=j,**r) for r in counts(g))
        c.extend(dict(series=s,arm=j,**r) for r in completion(g,5 if j=='A' else 1))
    write(a,out,'action_time');write(b,out,'action_budget');write(c,out,'action_finish')
    print(pd.DataFrame(a)[['series','arm','n','n_call','n_prose','n_next_ok','param_end_tail_ms_50','call_end_tail_ms_50','call_end_overlap_live_s','gap_live_s']].round(4))
    print(pd.DataFrame(b).query('series=="pilot" and arm=="B" and fraction==.062 and group=="all"')[['target','n','upper_bound','min90','frac90']])
if __name__=='__main__':main(*map(Path,sys.argv[1:3]))
