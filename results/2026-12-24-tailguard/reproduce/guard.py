"""Stress the opportunity against shorter P slack and protected D-side stages.
No throughput simulation. Fixed observed endpoints, no activity predicted by the matching.
"""
from openings import *

def exclude(w,periods):
    iv=union(periods,0,w['deadline'])
    pieces=[]
    for a,b in w['idle']:
        cur=a
        for c,d in iv:
            if d<=cur:continue
            if c>=b:break
            if c>cur:pieces.append((cur,c))
            cur=max(cur,d)
        if cur<b:pieces.append((cur,b))
    return {**w,'idle':pieces}

def main():
    root=Path(sys.argv[1])
    j=pd.read_csv(root/'job_events.csv')
    ranks=pd.read_csv(root/'rank_events.csv')
    cases=[]
    for (s,a,h),v in j.groupby(['series','arm','home']):
        z=ranks[(ranks.series==s)&(ranks.arm==a)&(ranks.home==h)]
        base=make(v,300)
        fin=list(zip(z.land,z.ready))
        pull=list(zip(z['get'],z.destination))
        prevent=[('none',[]),('write',fin),('local',fin+pull),('transfer',list(zip(z['get'],z.ready))),
                 ('queued',list(zip(v.enqueue,v.ready)))]
        for label,periods in prevent:
            w=exclude(base,periods)
            for mark in ['planned','exact']:
                for cutoff in ([512,2048] if mark=='exact' else [512]):
                    y=v[v[mark]<=cutoff].reset_index(drop=True)
                    for sec in [.2,.5,1.]:
                        if not w['idle']:
                            starts=ends=np.array([])
                            f=np.zeros((len(y),0),dtype=bool)
                        else:
                            starts,ends,e,f=matrix(y,w,sec,0)
                        for slack in [1.,2.,5.,10.,20.,np.inf]:
                            possible=f & (ends[None,:]<=y.start.values[:,None]+slack)
                            n=maxmatch(possible)
                            cases.append(dict(series=s,arm=a,home=h,protect=label,mark=mark,cut=cutoff,sec=sec,
                                       slack=slack,idle_s=sum(b-a for a,b in w['idle']),jobs=len(y),slots=len(starts),
                                       individually=possible.any(axis=1).sum(),matching=n))
    write(cases,root,'protected_intervals')

if __name__=='__main__':main()