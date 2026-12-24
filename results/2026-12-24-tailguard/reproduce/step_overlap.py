"""Extra simultaneous outputs over real sample steps. Same-target pairs, no alternative schedule.
python -B step_overlap.py OUT
"""
from pathlib import Path
from audit import write
from generation_gaps import K,data
import pandas as pd,numpy as np,sys
names=['both_header','both_land','ready_ns','first_item_ns']
def one(g,t):
    s=g.sort_values('first_step').copy()
    q=t[t.id.isin(s.id)]
    times=q.drop_duplicates('step').sort_values('step')
    ts=times.sample_ns.to_numpy()
    assert np.all(np.diff(ts)>0)
    f=np.searchsorted(ts,s.first_item_ns);e=np.searchsorted(ts,s.last_item_ns)
    assert np.all(e-f+1==s.out)
    assert (s.ready_ns.shift().fillna(-1)<s.both_header).all()
    prev=np.r_[-1,np.maximum.accumulate(e)[:-1]]
    s['out_prev_unstarted']=(s.first_item_ns.shift()>s.both_header)
    s['prev_idx']=prev
    for field in names+['first_ns','post_ns','queued_ns']:
        k=np.searchsorted(ts,s[field].to_numpy(),side='left' if field=='first_item_ns' else 'right')
        s['at_'+field]=k
        s['cover_'+field]=np.clip(prev+1-k,0,s.out.to_numpy())
    z=s[['cover_'+k for k in names]].to_numpy()
    assert (np.diff(z,axis=1)<=0).all()
    assert z[:,-1].sum()==s.out.sum()-len(ts)
    stages={'during_tcp':0,'after_land':1,'after_ready':2}
    for k,n in stages.items():s[k]=z[:,n]-z[:,n+1]
    # Independent reconstruction. For each incoming request, look at the union
    # of step timestamps from earlier entrants. Keep only the latest out_i steps.
    # Count the retained samples in each half-open interval. Check boundary
    # sensitivity by requiring both start and sample to be inside receipt.
    records=[];past=set()
    item={k:v.sample_ns.to_list() for k,v in q.groupby('id')}
    for row in s.itertuples():
        prev_times=sorted(past)[-row.out:]
        mask=times.sample_ns.isin(prev_times)
        assert mask.sum()==min(len(past),row.out)
        b=times.begin_ns.to_numpy()[mask]
        a=times.sample_ns.to_numpy()[mask]
        h,w,y,i=(getattr(row,k) for k in names)
        vals=[sum(a>x) for x in (h,w,y)]
        vals.append(sum(a>=i))
        assert vals==[getattr(row,'cover_'+k) for k in names]
        during=(a>h)&(a<=w)
        r0=(a>row.first0)&(a<=row.received0)
        r1=(a>row.first1)&(a<=row.received1)
        assert np.all(~during|(r0|r1))
        # Symmetric alternative: slower rank's entire receipt interval, including
        # when the other rank is still preparing, and the union on this job.
        late=r0 if row.received0>row.received1 else r1
        records.append(dict(during_begin=int(sum((a<=w)&(b>=h))),during_maybe=int(sum((b<w)&(a>h))),
            any_rank=int(sum(r0|r1)),last_rank=int(sum(late)),two_ranks=int(sum(r0&r1)),
            after_either=int(sum((a>min(row.first0,row.first1))&(a<=w))),
            head_zero=vals[0]==0,lost_on_link=vals[0]>0 and vals[1]==0,
            lost_on_write=vals[1]>0 and vals[2]==0,lost_on_wait=vals[2]>0 and vals[3]==0))
        past.update(item[row.id])
    s=pd.concat([s,pd.DataFrame(records,index=s.index)],axis=1)
    assert len(past)==len(ts)
    assert (s.during_begin<=s.during_tcp).all() and (s.during_maybe>=s.during_tcp).all()
    # The last retained count also equals the number of this job's actual
    # samples shared with one or more earlier starters.
    assert (s.cover_first_item_ns==np.maximum(0,np.minimum(prev-f+1,s.out))).all()
    return s
def main(out):
    j,r,t=data(out)
    parts=[]
    for (se,ar,de),g in j.groupby(K):
        u=t[(t.series==se)&(t.arm==ar)&(t.decode==de)]
        for which in ['full','common']:
            p=one(g[g.common] if which=='common' else g,u)
            parts.append(p.assign(population=which))
    a=pd.concat(parts)
    c=a[a.population=='common'].copy()
    b=pd.read_csv(out/'gap_pairs.csv')
    for arm in ['A','B']:
        d=c[c.arm==arm].merge(b,on=['series','decode','id'])
        assert np.all(d.cover_first_item_ns==d['excess_'+arm])
    columns=['id','out','cover_both_header','cover_both_land','cover_ready_ns','cover_first_item_ns',
                  'during_tcp','after_land','after_ready','during_begin','during_maybe','any_rank','last_rank','two_ranks',
                  'after_either','head_zero','lost_on_link','lost_on_write','lost_on_wait','out_prev_unstarted']
    tab=a.groupby(['population','series','arm']).agg({k:'size' if k=='id' else 'sum' for k in columns}).reset_index()
    tab=tab.rename(columns={'id':'n'})
    print(tab.T.to_string())
    c['session']=c.id.str.rsplit('-',n=1).str[0]
    d=c.groupby(['series','arm','session']).agg({k:'size' if k=='id' else 'sum' for k in columns}).reset_index()
    for name,obj in [('events',a),('sum',tab),('sessions',d)]:write(obj,out,'overlap_'+name)
if __name__=='__main__':main(Path(sys.argv[1]))
