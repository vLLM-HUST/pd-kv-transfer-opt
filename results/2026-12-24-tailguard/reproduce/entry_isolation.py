"""E5 preselected by planned arrival times and positions only. No peak or completion filtering.
Counts are numbers of client items per older stream. No assumption about actual device batch IDs.
Input: clean .npz timing files from Jun. No original text. All times in ms.
"""
from pathlib import Path
import sys,numpy as np,pandas as pd
from tcp_busy import get
from audit import write

def points(k,n,rate):
    rng=np.random.RandomState(int(rate*1000)+7)
    a=rng.gamma(1,1./rate,n).cumsum()
    a*=n/rate/a[-1]*1e3
    mod=np.arange(n)%k
    return a,mod

def find(a,mod,lo,hi,before,after):
    d=a[None,:]-a[:,None]
    keep=(np.diff(a,prepend=-np.inf)>=before)&(np.diff(a,append=np.inf)>=after)
    sel=keep[None,:]&(d>=lo)&(d<=hi)
    same=(mod[None,:]==mod[:,None])
    both=((same&sel).any(0)&(~same&sel).any(0))
    ix,jx=np.where(sel&both[None,:])
    return ix,jx,same[ix,jx]

def count(v,ii,jj,h,dir):
    a,g,f,ok=v
    assert ok.all()
    rv=[]
    # No exclusion based on whether the earlier job is still active.
    for i,j in zip(ii,jj):
        r=f[i]+a[i]-a[j]
        idx=np.searchsorted(r,np.arange(-2,4)*h,side='left')
        r0=dict(zip(['pre2','pre','window','after','after2'],np.diff(idx)))
        r0.update(active=int(r[0]<-h and r[-1]>=2*h),started=int(r[0]<-h),
                  first_diff=r[0],last_diff=r[-1])
        rv.append(r0)
    return pd.DataFrame(rv).add_prefix(dir+'_')

def check(a,mod,z,x,lo,hi,before,after,h):
    i,j,same=find(a,mod,lo,hi,before,after)
    if len(i)==0:return None,None
    r=pd.DataFrame(dict(old=i,new=j,same=same,age=a[j]-a[i]))
    for dir,f in [('b',z),('d',x)]:
        r=r.join(count(f,i,j,h,dir))
    p=r.groupby(['new','same']).mean().unstack()
    cols=p.columns.levels[0]
    e=pd.DataFrame(dict(pos=p.index.to_list())).set_index('pos')
    for c in cols:
        e[c+'_on']=p[c,True];e[c+'_off']=p[c,False]
    for s in ['b','d']:
        for tag in ('on','off'):
            e[s+'_change_'+tag]=e[s+'_window_'+tag]-e[s+'_pre_'+tag]
        e[s+'_net']=e[s+'_change_on']-e[s+'_change_off']
        e[s+'_net_recovery']=e[s+'_after_on']-e[s+'_after_off']-(e[s+'_pre_on']-e[s+'_pre_off'])
    return r,e.reset_index()

def main(src,out):
    raw=pd.read_csv(out/'tcp_raw_runs_early.csv',dtype={'rate':str})
    y=raw[(raw.stage=='E5')&(raw.workload=='random')&raw.config.str.startswith('31')]
    rows,all_e,reports,cohorts=[],[],[],[]
    v={(f.config,f.rate):get(src,f)[1] for f in y.itertuples()}
    E=pd.read_csv(out/'busy_events.csv')
    A=pd.read_csv(out/'busy_requests.csv')
    positions=[]
    for (config,rate),b in v.items():
        if config not in ['31_B2','31_B3']:continue
        k=int(config[-1]);a0=b[0]
        a,m=points(k,len(a0),float(rate))
        assert abs(a0-(a-a[0])).max()<8.65
        pdlabel='31_1P1D' if k==2 else '31_1P2D'
        d=v[pdlabel,rate]
        tag=dict(config=config,test=pdlabel,rate=float(rate))
        for name,pars in [('main',(3000,11000,1200,1000,500)),('quiet_both1.5',(3000,11000,1500,1500,500)),
                     ('quiet_both1',(3000,11000,1000,1000,500)),('quiet_half',(3000,11000,500,500,500)),
                     ('all',(3000,11000,0,0,500)),('recent',(3000,7500,1200,1000,500)),
                     ('older',(7500,11000,1200,1000,500)),('shorter',(3000,11000,1200,1000,400)),
                     ('longer',(3000,11000,1200,1000,750))]:
            r,t=check(a,m,b,d,*pars)
            if r is None:continue
            if name=='main':
                rows.append(r.assign(**tag));all_e.append(t.assign(**tag))
            summary=dict(**tag,variant=name,n=len(t),comparisons=len(r),prior_active=r.b_active.sum(),
                 pd_active=r.d_active.sum(),n_negative=(t.b_net<0).sum(),n_pd_negative=(t.d_net<0).sum(),
                 b_min=t.b_net.min(),b_max=t.b_net.max())
            summary.update(t.drop(columns=['pos']).mean().to_dict())
            reports.append(summary)
        # Event pairs count is a retrospective descriptor; do not treat as an exogenous regressor.
        sub=E[(E.config==config)&(E.rate==float(rate))&E.unique]
        q=A[(A.ref==config)&(A.rate==float(rate))&(A.test==pdlabel)].copy().sort_values('pos')
        assert np.array_equal(q.pos,np.arange(len(a)))
        q['encounter']=q.pos.map(sub.groupby('victim').size()).fillna(0).astype(int)
        q['roll_delta']=np.maximum.accumulate((q.test_start+q.test_end).to_numpy())-np.maximum.accumulate((q.base_start+q.base_end).to_numpy())
        q['earlier']=q.end_delta<0
        q['mean_d']=q.end_delta
        for h in (6,9,12,14):
            lag=a[None,:]-a[:,None]
            q['next'+str(h)]=((lag>0)&(lag<=h*1000)&(m[None,:]==m[:,None])).sum(1)
            q['prev'+str(h)]=((lag<0)&(lag>=-h*1000)&(m[None,:]==m[:,None])).sum(1)
        positions.append(q[['ref','test','rate','pos','roll_delta','earlier','encounter','end_delta','first_delta','next6','next9','next12','next14','prev6','prev9','prev12','prev14']])
        for c in ['encounter','next12','next14']:
            u=q.groupby(c).agg(n=('pos','size'),early=('earlier','sum'),first=('first_delta','mean'),end=('end_delta','mean'),
                regular=('cap_delta','mean'),excess=('excess_delta','mean')).rename_axis('count').reset_index()
            cohorts.append(u.assign(**tag,which=c))
    s=pd.DataFrame(reports)
    z=s[s.variant=='main']
    assert z.n_negative.sum()==z.n.sum()
    assert z.comparisons.sum()==z.prior_active.sum()
    print(z[['config','rate','n','comparisons','pd_active','b_pre_on','b_window_on','b_after_on','b_pre_off','b_window_off','b_after_off','b_net',
             'd_pre_on','d_window_on','d_after_on','d_net']].round(3).to_string(index=False))
    print(s.groupby('variant')[['n','n_negative','comparisons','pd_active']].sum())
    for nm,q in [('series',pd.concat(rows)),('points',pd.concat(all_e)),('summary',s),('cohort',pd.concat(cohorts)),('order',pd.concat(positions))]:
        write(q,out,'isolated_'+nm)
if __name__=='__main__':main(*map(Path,sys.argv[1:3]))
