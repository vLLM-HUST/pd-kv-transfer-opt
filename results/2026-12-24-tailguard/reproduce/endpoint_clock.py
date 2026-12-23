"""Does restoring a new remote state coincide with slower progress of other flows?
Data from inflight.py only. Additive units are request-ms, never makespan.
Every exposure is taken at the LEFT sample clock. Count intervals once per
request for paired comparisons, once per step for event windows.
"""
from pathlib import Path
import sys,numpy as np,pandas as pd,gzip
from audit import write,ATT,STATE
K=['series','arm','decode']; S=K+['step']; J=K+['id']
markers={'read':('get_ns','restored_ns'),'headers':('pull_ns','first_ns'),
         'wire':('first_ns','received_ns'),'write':('received_ns','ready_ns'),
         'active':('get_ns','ready_ns'),'backlog':('queued_ns','get_ns')}

def intervals(times,rows,left,right):
    assert (rows[right]>=rows[left]).all()
    on=np.searchsorted(np.sort(rows[left]),times,side='right')
    off=np.searchsorted(np.sort(rows[right]),times,side='right')
    assert (on>=off).all()
    return on-off
def load(out):
    j=pd.read_csv(out/'inflight_jobs.csv')
    r=pd.read_csv(out/'inflight_ranks.csv')
    t=pd.read_csv(out/'inflight_items.csv.gz')
    t=t.merge(j[J+['out','prompt']],on=J,validate='m:1')
    t['remain']=t['out']-t['item']
    t['context']=t.prompt+t['item']-1
    t=t.sort_values(S+['id']).reset_index(drop=True)
    g=t.groupby(J,sort=False)
    t['gap']=g.client_ns.diff()/1e6
    t['sample']=g.sample_ns.diff()/1e6
    t['prev_ns']=g.sample_ns.shift(1)
    t['prev_size']=g['size'].shift(1)
    t['host']=(t.sample_ns-t.begin_ns)/1e6
    t['pre']=t['sample']-t.host
    t['same_members']=(t['size']==t.prev_size)&(t.entry==0)
    t['sid']=t.id.str.rsplit('-',n=1).str[0]
    t['end']=t.remain==0
    z=t.groupby(S).agg(max_remaining=('remain','max'),footprint=('context','sum'),qmax=('context','max'),
                  ends=('end','sum'),rids=('id',lambda x:' '.join(x)))
    st=t.drop_duplicates(S)[S+['size','entry','sample_ns','begin_ns']].join(z,on=S,validate='1:1')
    H=[]
    for (e,a,d),x in st.groupby(K):
        x=x.copy()
        assert np.array_equal(x.step,np.arange(len(x)))
        R=r[(r.series==e)&(r.arm==a)]
        for prefix,rows in [('',R[R.decode==d]),('peer_',R[R.decode!=d])]:
            for col,(l,rr) in markers.items():
                x[prefix+col]=intervals(x.sample_ns,rows,l,rr)
            assert (x[prefix+'active']<=2).all()
            assert (x[prefix+'active']>=x[prefix+'read']+x[prefix+'wire']+x[prefix+'headers']+x[prefix+'write']).all()
        H.append(x)
    st=pd.concat(H,ignore_index=True)
    st['pace']=st.groupby(K).sample_ns.diff()/1e6
    assert len(st)==73725
    take=st.drop(columns=['size','entry','begin_ns','rids','pace']).copy()
    take['step']+=1
    take=take.rename(columns={'sample_ns':'prev_ns'})
    t=t[t.item>1].copy()
    t['prev_ns']=t.prev_ns.astype(np.int64)
    k=t.merge(take,on=S+['prev_ns'],validate='m:1')
    assert len(k)==len(t)==93480
    assert ((k.same_members==(k.ends.eq(0)&k.entry.eq(0)))).all()
    return j,r,k,st

def match(k,s):
    n=['decode','id','item','sid']
    w=k[k.series==s]
    u=w[w.arm=='A'].merge(w[w.arm=='B'],on=n,suffixes=('_a','_b'),validate='1:1')
    assert (u.context_a==u.context_b).all()
    u['wf']=np.sign(u.write_b-u.write_a)
    u['bf']=np.sign(u.size_b-u.size_a)
    u['clean']=(u.read_a==0)&(u.read_b==0)&u.same_members_a&u.same_members_b
    u['event']=np.select([u.entry_a.eq(1)|u.entry_b.eq(1),(u.read_a>0)|(u.read_b>0),u.wf<0,u.wf>0],
               ['new_entry','local_read','more_A','more_B'],default='equal')
    u['series']=s
    for c in ['gap','sample','host','pre']:u['d_'+c]=u[c+'_b']-u[c+'_a']
    return u

def spec(x):
    r=dict(n=len(x),requests=x.id.nunique(),sessions=x.sid.nunique(),positive=(x.d_sample>0).sum(),
          mean_a=x.sample_a.mean(),mean_b=x.sample_b.mean(),delta=x.d_sample.mean(),p50=x.d_sample.median(),
          sample_ms=x.d_sample.sum(),client_ms=x.d_gap.sum(),host_ms=x.d_host.sum(),pre_ms=x.d_pre.sum(),
          coverage_a=(x.write_a>0).sum(),coverage_b=(x.write_b>0).sum())
    return r
def decompose(k,out):
    tables=[];summary=[];n0=[];cross=[]
    gold=pd.read_csv(out/'inflight_size.csv')
    for s in ['pilot','diag']:
        u=match(k,s)
        a=gold[(gold.series==s)&(gold.subset=='all')].iloc[0]
        assert len(u)==a.n and abs(u.d_sample.sum()-a.sum_worker_ms)<.01 and abs(u.d_gap.sum()-a.sum_client_ms)<.01
        tables.append(u[['series','decode','sid','id','item','step_a','step_b','size_a','size_b','write_a','write_b','read_a','read_b',
                      'peer_write_a','peer_write_b','entry_a','entry_b','event','clean','sample_a','sample_b','gap_a','gap_b','d_host','d_pre']])
        eq=u.size_a==u.size_b
        for name,f in [('all',u),('clean',u[u.clean]),('stable_equal',u[u.clean&eq]),('solo',u[u.clean&eq&u.size_a.eq(1)]),
                      ('same_write_count',u[u.clean&(u.wf==0)]),('no_write',u[u.clean&(u.write_a==0)&(u.write_b==0)])]:
            summary.append(dict(series=s,subset=name,category='any',**spec(f)))
            for group,x in f.groupby('event'):
                summary.append(dict(series=s,subset=name,category=group,**spec(x)))
            if name in ['clean','stable_equal','solo','same_write_count']:
                for (aa,bb),q in f.groupby(['write_a','write_b']):
                    cross.append(dict(series=s,subset=name,key='write',aa=aa,bb=bb,**spec(q)))
                for (aa,bb),q in f.groupby(['size_a','size_b']):
                    cross.append(dict(series=s,subset=name,key='size',aa=aa,bb=bb,**spec(q)))
                for sign,q in f.groupby('bf'):
                    cross.append(dict(series=s,subset=name,key='size_direction',aa=-sign,bb=0,**spec(q)))
        h=k[k.series.eq(s)&k.same_members&k.read.eq(0)].drop_duplicates(S)
        for key,q in h.groupby(['arm','size','write']):
            n0.append(dict(series=s,arm=key[0],batch=key[1],ranks=key[2],steps=len(q),
                         avg=q['sample'].mean(),p50=q['sample'].median(),p90=q['sample'].quantile(.9)))
    write(summary,out,'ep_paired')
    write(n0,out,'ep_speed')
    write(cross,out,'ep_cross')
    raw=pd.concat(tables,ignore_index=True).to_csv(index=False,float_format='%.9g',lineterminator='\n')
    with (out/'ep_pairs.csv.gz').open('wb') as f:
        with gzip.GzipFile(filename='',fileobj=f,mode='wb',compresslevel=6,mtime=0) as g:g.write(raw.encode('utf8'))
    print(pd.DataFrame(summary).query('subset in ["all","stable_equal"]').round(3).to_string(index=False))


def event(st,r,sizes=(3,5,10,20)):
    rows=[]
    for (e,a,d),v in st.groupby(K):
        v=v.sort_values('step')
        q=r[r.series.eq(e)&r.arm.eq(a)]
        z=q[q.decode==d].groupby('id').agg(recv=('received_ns','min'),second=('received_ns','max'),
             first_done=('ready_ns','min'),done=('ready_ns','max'),local=('get_ns','min'),header=('first_ns','min'),
             mean_bytes=('wire_B','mean'),max_bytes=('wire_B','max'))
        pe=q[q.decode!=d].groupby('id').agg(recv=('received_ns','min'),second=('received_ns','max'),
             first_done=('ready_ns','min'),done=('ready_ns','max'),local=('get_ns','min'),header=('first_ns','min'),
             mean_bytes=('wire_B','mean'),max_bytes=('wire_B','max'))
        m=v.sample_ns.to_numpy()
        B=v['size'].to_numpy()
        ent=v.entry.to_numpy()
        ex=v.ends.to_numpy()
        rem=v.max_remaining.to_numpy()
        times=v.pace.to_numpy()
        C=v.write.to_numpy();L=v.read.to_numpy()
        for name,u in [('local',z),('peer',pe)]:
            for lab in ['recv','second','first_done','done','local','header']:
                t0=u[lab].to_numpy()
                for i,req,time,b in zip(np.searchsorted(m,t0),u.index,t0,u.max_bytes):
                    for h in sizes:
                        if i<=h or i+h>=len(m):continue
                        # Interval spanning the anchor can be length-biased; exclude it from both means.
                        p=np.arange(i-h-1,i+h)
                        assert m[i-1]<time<=m[i]
                        # Include fixed positions of existing jobs. 'enough' never asks what
                        # happens after the anchor; remaining outputs are fixed by the replay.
                        stable_before=(not ent[i-h:i].any()) and (not ex[i-h-1:i-1].any())
                        if not stable_before:continue
                        has_old=rem[i-1]>=h+1
                        stable=(not ent[i:i+h+1].any()) and (not ex[i-1:i+h].any())
                        if not has_old:continue
                        if stable:assert (B[i-h-1:i+h+1]==B[i]).all()
                        prev=times[i-h:i]
                        aft=times[i+1:i+1+h]
                        row=dict(series=e,arm=a,decode=d,id=req,side=name,anchor=lab,ns=time,step=i,h=h,batch=B[i-1],
                               stable=int(stable),max_payload=b,old_remaining=rem[i-1],
                               pre=prev.mean(),cross=times[i],after=aft.mean(),diff=aft.mean()-prev.mean(),
                               pre_rate=1000/prev.mean(),after_rate=1000/aft.mean(),
                               prev_active=C[p[0:h]].mean(),next_active=C[p[-h:]].mean(),
                               prior0=C[i-1],now=C[i],no_read=int(L[p].max()==0),no_write_before=int(C[p[:h+1]].max()==0),
                               no_write=int(C[p].max()==0))
                        if h==5:
                            for j,pos in enumerate(p):
                                rel=j-h
                                row['t'+str(rel)]=times[pos+1]
                                row['w'+str(rel)]=C[pos]
                        rows.append(row)
    return pd.DataFrame(rows)

def one(q):
    return dict(n=len(q),higher=(q['diff']>0).sum(),pre=q.pre.mean(),post=q.after.mean(),
               difference=q['diff'].mean(),p50=q['diff'].median(),p10=q['diff'].quantile(.1),p90=q['diff'].quantile(.9),
               before_ranks=q.prev_active.mean(),after_ranks=q.next_active.mean())

def summarize(q,out):
    write(q[q.h==5],out,'ep_events')
    summaries=[]
    def groups(q,tag):
        for (h,d,a,side,k),w in q.groupby(['h','series','arm','side','anchor']):
            summaries.append(dict(width=h,series=d,arm=a,side=side,event=k,subset=tag,**one(w)))
    stable=q[q.stable==1]
    groups(q,'past_and_fixed_length')
    groups(stable,'stable')
    groups(stable[(stable.no_read==1)&(stable.no_write_before==1)&(stable.anchor=='recv')],'clean')
    groups(stable[(stable.no_read==1)&(stable.prev_active==1)&(stable.next_active==2)&(stable.anchor=='second')],'one_two')
    groups(stable[(stable.no_read==1)&(stable.prev_active==2)&(stable.next_active==1)&(stable.anchor=='first_done')],'two_one')
    write(summaries,out,'ep_event_summary')
    ref=q[q.anchor=='recv']
    cols=['series','arm','h','ns','id','anchor','max_payload']
    f=ref[ref.side.eq('local')].merge(ref[ref.side.eq('peer')],on=cols,suffixes=('','_peer'),validate='1:1')
    assert (f.decode!=f.decode_peer).all()
    f['net']=f['diff']-f.diff_peer
    f['both']=f.stable.eq(1)&f.stable_peer.eq(1)
    f['clean']=f.both&f.no_read.eq(1)&f.no_write_before.eq(1)&f.no_read_peer.eq(1)&f.no_write_peer.eq(1)
    write(f[f.h==5],out,'ep_peer')
    w=[]
    for subset,sel in [('known',f.index==f.index),('stable',f.both),('strict',f.clean),('one_page',f.both&(f.max_payload==53166080))]:
        for (width,s,a),v in f[sel].groupby(['h','series','arm']):
            w.append(dict(width=width,subset=subset,series=s,arm=a,n=len(v),streams=v.batch.sum(),change=v['diff'].mean(),
                 change_peer=v.diff_peer.mean(),delta=v.net.mean(),p50=v.net.median(),positive=(v.net>0).sum()))
    write(w,out,'ep_peer_summary')
    print('Before/after steady batches')
    print(pd.DataFrame(summaries).query('width==5 and event=="recv" and subset=="stable"').round(3).to_string(index=False))
    print('Both D controls')
    print(pd.DataFrame(w).query('width==5').round(3).to_string(index=False))

def main(out):
    j,r,k,st=load(out)
    decompose(k,out)
    q=event(st,r)
    summarize(q,out)
if __name__=='__main__':main(Path(sys.argv[1]))
