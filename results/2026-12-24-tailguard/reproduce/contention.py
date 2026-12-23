"""Timing of identical handoffs under local versus peer activity. No intervention implied."""
from audit import *
STAGES=['early_wait','wait','restore','launch','first','tcp','finish','service']

def stats(arr):
    a=np.array(arr)
    return dict(n=len(a),mean=a.mean(),p10=np.quantile(a,.10),p50=np.quantile(a,.50),
                p90=np.quantile(a,.9),total=a.sum())

def mark(g,x,steps):
    y=g.copy()
    for key,h in [('D',True),('other',False)]:
        q=x[np.equal(x.home==y.home.iloc[0],h)]
        t=y.land.values[:,None]
        y[key]=((q.ready.values[None,:]<t)&(q.end.values[None,:]>=t)).sum(axis=1)
    if y.d2h.notna().all():
        ts=steps.begin.values;te=(steps.begin+steps.duration).values
        t=y.d2h_start.values[:,None]
        y['P']=((ts[None,:]<t)&(t<=te[None,:])).sum(axis=1)
        assert y.P.max()<=1
    return y

def pair(df,left,right,series,label):
    take=lambda g: df[(df.series==g[0])&(df.arm==g[1])&(df.pages==1)]
    m=take(left).merge(take(right),on=['home','id','rank'],suffixes=['_A','_B'],validate='1:1')
    pairs=[]
    for key in ['D','other','near_25','near_50','near_100','near_200','near_500','peer_100','P']:
        a,b=m[key+'_A'],m[key+'_B']
        if a.isna().any() or b.isna().any():continue
        kind='finish' if key!='P' else 'd2h'
        for rk in [-1,0,1]:
            q=m if rk==-1 else m[m['rank']==rk]
            agg=q[(q[key+'_A']>0)!=(q[key+'_B']>0)]
            for way in ('both','A_busy','B_busy'):
                z=agg if way=='both' else agg[(agg[key+'_A']>0)==(way=='A_busy')]
                if not len(z): continue
                d=(z[kind+'_A']-z[kind+'_B'])*np.where(z[key+'_A']>0,1,-1)
                pairs.append(dict(series=series,series_pair=label,signal=key,rank=rk,condition=way,
                                   n_pair=len(q),id_distinct=z.id.nunique(),n_higher=(d>0).sum(),**stats(d)))
    return pairs

def main():
    out=Path(sys.argv[1])
    jobs=pd.read_csv(out/'job_events.csv');r=pd.read_csv(out/'rank_events.csv')
    p=pd.read_csv(out/'p_steps.csv')
    out1=[];out2=[];out3=[];out4=[];out5=[];out6=[];out7=[];marked=[]
    for (series,arm),k in r.groupby(['series','arm']):
        ix=dict(series=series,arm=arm)
        j=jobs[(jobs.series==series)&(jobs.arm==arm)]
        steps=p[(p.series==series)&(p.arm==arm)]
        st=steps[steps.batch==1]
        for lo,hi in [(0,128),(128,512),(0,512),(512,1024),(1024,2048),(2048,4096)]:
            v=st[(st.tokens>lo)&(st.tokens<=hi)]
            out6.append(dict(**ix,min_excl=lo,max_incl=hi,**stats(v.duration)))
        g=pd.concat([mark(v,j,steps) for _,v in k.groupby('home')])
        marked.append(g)
        for (home,rk),v in g.groupby(['home','rank']):
            v=v.sort_values('get')
            err=v['get']-v.ready.shift()
            assert (err.dropna()>=0).all() and (v.enqueue.diff().dropna()>=0).all()
            # A task is a single-rank restore, pull, final copy and completion event.
            wait_to_free=(v.ready.shift()-v.enqueue).clip(lower=0).fillna(0)
            out1.append(dict(**ix,home=home,rank=rk,n=len(v),inversions=(v.enqueue.diff()<0).sum(),
                overlaps=(err<0).sum(),min_gap=err.min(),wait=v.wait.sum(),
                previous=wait_to_free.sum(),nonprev=v.wait.sum()-wait_to_free.sum(),**{i:v[i].sum() for i in STAGES[2:]}))
        one=g[g.pages==1].copy()
        assert (one.wire_B==53166080).all()
        for loc in ('both','D0','D1'):
            w=one if loc=='both' else one[one.home==loc]
            for rk in (-1,0,1):
                h=w if rk==-1 else w[w['rank']==rk]
                for key in ['D','other','near_25','near_50','near_100','near_200','near_500','peer_100','P']:
                    if key not in h: continue
                    for busy,z in h.groupby(h[key]>0):
                        kind='finish' if key!='P' else 'd2h'
                        out2.append(dict(**ix,home=loc,rank=rk,signal=key,busy=busy,field=kind,**stats(z[kind])))
        # Purely lagged signal, split by simultaneous peer activity.
        for (here,there),z in one.groupby([one.near_100>0,one.peer_100>0]):
            out5.append(dict(**ix,near=here,peer=there,**stats(z.finish)))
        if series=='diag':
            # Physical ordering alone, assuming one constant P-minus-D offset.
            lo=(g.d2h_end-g.header).max()
            hi=(g.d2h_start-g.request).min()
            assert lo<hi
            u=pd.read_csv(out/'joined.csv')
            b=u[(u.series==series)&(u.arm==arm)].merge(j[['id','ready']],on='id')
            out7.append(dict(**ix,clock_lo=lo,clock_hi=hi,**stats(b.free_s-b.ready)))
    x=pd.concat(marked)
    for series in ['pilot','diag']:
        a,b=(x[(x.series==series)&(x.arm==k)&x.critical].set_index('id') for k in 'AB')
        ix=a.index.intersection(b.index)
        for scope,sel in [('all',ix),('onepage',ix[a.loc[ix].pages==1])]:
            q,w=a.loc[sel],b.loc[sel]
            for t in STAGES+['kv']:
                u,v=(z[STAGES[:-1]].sum(axis=1) if t=='kv' else z[t] for z in [q,w])
                out3.append(dict(series=series,part=scope,field=t,n=len(q),meanA=u.mean(),meanB=v.mean(),
                                 diff=(v-u).mean(),up=(v>u).sum(),p50A=u.median(),p50B=v.median()))
        out4.extend(pair(x,(series,'A'),(series,'B'),series,'5v1'))
    for k in 'AB':
        out4.extend(pair(x,('pilot',k),('diag',k),k,'pilot_diag'))
    for rec,file in [(out1,'serial_rank'),(out2,'rank_load'),(out3,'rank_delta'),(out4,'matched_load'),
                     (out5,'peer_load'),(out6,'runner_host'),(out7,'clock_offset')]:
        write(rec,out,file)
    write(x[['series','arm','home','id','rank','D','other','P','near_100','peer_100','finish','d2h','pages']],out,'load_cases')

if __name__=='__main__':main()