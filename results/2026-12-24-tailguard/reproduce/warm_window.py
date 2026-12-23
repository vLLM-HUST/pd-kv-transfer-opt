"""Age D-resident history on the client+decode host clock, once per turn.
Only count other admissions whose D HTTP post and both rank queue calls
lie strictly in the open interval. These are allocation demands, not device
timestamps nor claims about the contents of HBM at client submission.
python -B warm_window.py SNAPSHOT/tailguard-tcp-pilot-1p2d OUT
"""
from pathlib import Path
import json,sys,bisect
from collections import Counter
import pandas as pd,numpy as np
from audit import rows,events,write,PAGE,ATT,STATE
CAP=172
K=['series','arm','decode']
J=K+['id']
def inputs(src,out):
    jobs=pd.read_csv(out/'inflight_jobs.csv')
    rank=pd.read_csv(out/'inflight_ranks.csv')
    r=rank.groupby(J).agg(queued2=('queued_ns','max'),n=('rank','nunique')).reset_index()
    assert (r.n==2).all()
    jobs=jobs.merge(r,on=J,validate='1:1')
    plan=pd.read_csv(out/'plan.csv')
    plan=plan[['session','turn','first','id','W','base','exact','prev','best_age','prefix_tokens','prev_out','tool_gap_s','lcp']]
    jobs=jobs.merge(plan,on='id',validate='m:1')
    orig=[]
    for series,sub in [('pilot',src),('diag',src/'diagnosis')]:
        for a in 'AB':
            d=pd.read_csv(sub/a/'requests.csv')
            d['series']=series;d['arm']=a
            orig.append(d[J+['p_hbm','p_dram','d_hbm','d_after_hbm_blocks','d_dram_blocks','bytes','input','generated']])
    e=jobs.merge(pd.concat(orig),on=J,validate='1:1')
    assert len(e)==len(jobs)==816
    e['page']=e.W//PAGE;e['blocks']=(e.W+PAGE-1)//PAGE+3
    e['history']=(e.W-e.base)//PAGE
    assert (e.p_hbm.eq(0)&e.d_hbm.eq(0)).all()
    assert (e.prompt.eq(e.input)&e.prompt.eq(e.W+1)&e.out.eq(e.generated)).all()
    assert (2*e.blocks==e.d_after_hbm_blocks).all()
    assert (2*e.history==e.d_dram_blocks).all()
    assert (e.wire_B==e.bytes).all() and (e.wire_B==STATE+2*ATT*(e.blocks-e.history-3)).all()
    assert (e.finish_ns>=e.last_item_ns).all()
    assert (e.submit_ns<=e.post_ns).all() and (e.post_ns<=e.queued_ns).all()
    assert (e.queued_ns<=e.queued2).all() and (e.queued2<=e.ready_ns).all()
    return e.sort_values(K+['turn','id'])
def one(g):
    records=[]
    prev={}
    for f in g.itertuples():
        s=f.session
        if s in prev:
            t=prev[s]
            assert f.turn>t.turn
            if t.turn+1!=f.turn:
                prev[s]=f;continue
            assert t.finish_ns<=f.submit_ns
            same= min(f.W,t.W,f.prefix_tokens)//PAGE
            base=dict(series=f.series,arm=f.arm,decode=f.decode,id=f.id,session=s,previous=t.id,
                      prev_turn=t.turn,prev_finish=t.finish_ns,prev_sample=t.last_item_ns,
                      submit=f.submit_ns,post=f.post_ns,enqueue=f.queued_ns,
                      earliest_receive=f.received_ns,tail=(t.finish_ns-t.last_item_ns)/1e6,
                      tool_s=f.tool_gap_s,gap_s=(f.submit_ns-t.finish_ns)/1e9,
                      before_D_s=(f.post_ns-f.submit_ns)/1e9,ttl_s=(f.post_ns-t.finish_ns)/1e9,
                      history=f.history,adj=same,prev_blocks=t.blocks,blocks=f.blocks,base=f.base,exact=f.exact,
                      one_wire=f.wire_B,client_first_s=(f.client_first_ns-f.submit_ns)/1e9)
            other=g[g.session!=s]
            for label,lo,hi in [
               ('all',t.finish_ns,f.post_ns),('tool',t.finish_ns,f.submit_ns),
               ('p',f.submit_ns,f.post_ns),('last',t.last_item_ns,f.post_ns),
               ('tight100',t.finish_ns+10**8,f.post_ns-10**8),
               ('tight1000',t.finish_ns+10**9,f.post_ns-10**9),
               ('tool_stress',t.last_item_ns-10**8,f.submit_ns+10**8)]:
                a=other[(other.post_ns>lo)&(other.queued2<hi)].sort_values('queued2')
                base[label+'_n']=len(a)
                base[label+'_blocks']=a.blocks.sum()
                base[label+'_pages']=a.page.sum()
                base[label+'_maxpg']=sum(max(v) for _,v in a.groupby('session').page)
                if label=='all':
                    q=a[a.blocks.cumsum()>=CAP]
                    base['cross_at']=int(q.queued2.iat[0]) if len(q) else -1
                    base['cross_id']=q.id.iat[0] if len(q) else ''
                    base['who']='none' if not len(q) else ('tool' if q.queued2.iat[0]<f.submit_ns else 'p')
                    base['sec_before_cross']=((q.queued2.iat[0]-t.finish_ns)/1e9 if len(q) else None)
                    base['post_after_cross']=((f.post_ns-q.queued2.iat[0])/1e9 if len(q) else None)
            # Include any queued D allocation overlapping the tool gap, including
            # all that are active on the final step of the previous request.
            for label,dt in [('maybe',0),('maybe100',10**8)]:
                a=other[(other.finish_ns>=t.last_item_ns-dt)&(other.post_ns<=f.submit_ns+dt)]
                base[label]=a.blocks.sum()
            records.append(base)
        prev[s]=f
    return records
def main(src,out):
    g=inputs(src,out)
    w=pd.DataFrame([b for _,v in g.groupby(K) for b in one(v)])
    assert (w.adj<=w.history).all()
    write(w,out,'warm_path')
    q=[]
    for (ss,a),h in w.groupby(K[:2]):
        u=g[(g.series==ss)&(g.arm==a)]
        for cut in [0,1,5]:
            b=h[(h.adj>=cut)]
            if cut==0:assert len(h)<=len(u)-u.session.nunique()
            q.append(dict(series=ss,arm=a,cut=cut,n=len(b),homes=u.session.nunique(),
                complete=len(u),local_hbm_P=u.p_hbm.sum(),local_hbm_D=u.d_hbm.sum(),pages_all=u.history.sum(),
                D_store_GB=2*ATT*u.history.sum()/1e9,forward_GB=u.wire_B.sum()/1e9,
                adj=b.adj.sum(),B=2*ATT*b.adj.sum(),early=(b.who=='tool').sum(),later=(b.who=='p').sum(),
                tool_min=b.tool_blocks.min(),tool_med=b.tool_blocks.median(),tool95=b.tool_blocks.quantile(.95),
                tool_s=b.gap_s.median(),before_D_s=b.before_D_s.median(),
                all_min=b.all_blocks.min(),all_med=b.all_blocks.median(),p_min=b.p_blocks.min(),
                p_med=b.p_blocks.median(),early_0=(b.tool_n==0).sum(),
                full_jobs=(b.all_blocks>=CAP).sum(),full_after_submit=(b.p_blocks>=CAP).sum(),
                full_100ms=(b.tight100_blocks>=CAP).sum(),full_1s=(b.tight1000_blocks>=CAP).sum(),
                all_minpg=b.all_maxpg.min(),dedup_pagestest=(b.all_maxpg>=CAP).sum(),
                one_room=((b.adj+3+b.maybe)<=CAP).sum(),new_room=((b.blocks+b.maybe)<=CAP).sum(),
                maybe100_room=((b.blocks+b.maybe100)<=CAP).sum(),
                med_to_cross=b.sec_before_cross.median(),med_to_post=b.post_after_cross.median()))
    write(q,out,'warm_summary')
    print(pd.DataFrame(q).query('cut==1').set_index(['series','arm']).T.to_string())
if __name__=='__main__':main(Path(sys.argv[1]),Path(sys.argv[2]))
