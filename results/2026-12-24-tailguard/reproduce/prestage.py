"""Can ordinary asynchronous reverse write-back already buy most of the possible P relief?
Observed successful chains and clocks stay fixed. A payload FIFO, no latency model for NPU or DMA.
Slot use, cache pollution, competing forward traffic and spec changes MUST be assessed separately.
"""
from pathlib import Path
import sys,heapq,itertools,math
from collections import Counter,defaultdict
import numpy as np
import pandas as pd
from placement import load,Conf,transfer,run_session,write,STATE,BYTE
from pressure import edf

EPS=1e-8
def timeline(groups,actual,clock):
    lastentry=0
    events=[];new={}
    for s,g in groups.items():
        w=[t for t in g if t.row.id in actual]
        assert g[:len(w)]==w
        if not w:continue
        new[s]=w
        last=-1
        for t in w:
            name=t.row.id;row=actual[name]
            start=row.start_s
            release=min(row.end_s,max(start,row.start_s+row.ttft_s))
            if clock=='end':release=row.end_s
            assert last<=start+1e-6 and release>=start
            events.extend([(start,1,s,t.k),(release,2,s,t.k)])
            last=release
    events.sort()
    return new,events

def run(g,events,k,rate,mode,thresh=0,setup=0,hw=False,penalty=0):
    """Every P choice stores its result before the next request.
    A reverse copy publishes an immutable checkpoint. Even a late return may
    help a future branch. We charge every scheduled byte, including wasted ones.
    """
    loop=events[:];heapq.heapify(loop);busy=0
    c=Conf(restore='exact',transfer='slice',limit=k)
    p={s:[0] for s in g};d={s:[0] for s in g}
    accepted={};sent={};pending=defaultdict(set);st=Counter();ranks=[]
    need_jobs=[];perD=Counter();n=0;lat=[]
    while loop:
        now,kind,s,i=heapq.heappop(loop)
        t=g[s][i-1];T=t.row.W
        if kind==0:
            p[s].append(i);pending[s].remove(i)
            continue
        if kind==1:
            n+=1
            ap,rp=t.hit(p[s],c)
            ad,rd=t.hit(d[s],c)
            assert ad>=ap and rd>=rp
            w=T-rd
            assert w==t.row.exact
            action=w<=k;accepted[s,i]=action
            st['work']+=w
            if not action:
                st['forward']+=transfer(T,ad,rd,'slice')
                st['p_initial']+=T-rp;st['p']+=T-rp
                st['extra']+=rd-rp
                if rd>rp:
                    gap=rd-rp;st['lag']+=1
                    st['peak']=max(gap,st['peak'])
                    if pending[s]:
                        st['waiting_lag']+=1;st['waiting_work']+=gap
                    if mode=='demand':
                        B=transfer(rd,ap,rp,'slice')
                        # Compare only the incremental work, at an assumed marginal P token rate.
                        if penalty==0 or gap>penalty*(B/(125e6*rate)+setup):
                            st['reverse']+=B;st['copies']+=1
                            st['repaired']+=gap;st['p']-=gap
                p[s].append(i)
            else:
                st['local']+=1;st['d']+=w
                if pending[s]:st['pending_at_d']+=1
            d[s].append(i)
        elif kind==2:
            if not accepted[s,i] or mode in ('none','demand'):continue
            ap,rp=t.hit(p[s],c)
            v=T-rp
            if v<=0:continue
            if mode=='coalesce':
                future=list(p[s])+list(pending[s])
                _,r2=t.hit(future,c)
                # Omit if the remaining gap after already announced copies is too small.
                if T-r2<thresh:continue
            elif mode=='lag':
                if v<thresh:continue
            elif mode=='every':
                if t.row.exact<thresh:continue
            else:raise ValueError(mode)
            B=transfer(T,ap,rp,'slice')
            # FIFO among copy-ready requests, share link across D0/D1, stage cost outside the line.
            start=max(busy,now+setup);end=start+B/(125e6*rate)
            st['queue']+=start-now-setup;st['reverse']+=B;st['copies']+=1;st['state']+=STATE
            st['wait_max']=max(st['wait_max'],start-now-setup);st['covered']+=T-ap
            st['peak_packet']=max(st['peak_packet'],B)
            st['finish']=end;busy=end
            pending[s].add(i)
            heapq.heappush(loop,(end,0,s,i))
            if i<len(g[s]):
                task=g[s][i]
                sent[s,i+1]=[now+setup,end,B]
        else:raise AssertionError
    deadlines={(s,i):t for t,kind,s,i in events if kind==1}
    for key,(ready,end,B) in sent.items():
        deadline=deadlines[key];time=deadline-ready
        lat.append(max(end-deadline,0))
        st['with_next']+=1;st['next_PD']+=int(not accepted[key])
        st['done']+=int(end<=deadline)
        st['done_PD']+=int(end<=deadline and not accepted[key])
        st['single_infeasible']+=int(B>125e6*rate*time)
        need_jobs.append((ready,deadline,B/(125e6*rate)))
    assert not any(pending.values())
    assert st['work']+st['extra']-st['repaired']==st['p']+st['d']
    if mode=='demand' and not penalty:assert st['p']+st['d']==st['work']
    keys='work local p d lag peak extra waiting_work waiting_lag forward reverse state copies covered peak_packet with_next next_PD done done_PD single_infeasible queue wait_max finish repaired pending_at_d'.split()
    return dict(n=n,**{u:st[u] for u in keys},remaining=st['extra']-st['repaired'],
               edf_excess=edf(*zip(*need_jobs)) if need_jobs else 0,
               p90_late=np.quantile(lat,.9) if lat else 0)
def main():
    out=Path(sys.argv[1])
    groups=load(out);data=pd.read_csv(out/'joined.csv')
    rows=[]
    for (batch,arm),v in data.groupby(['series','arm'],sort=False):
        actual={r.id:r for r in v.itertuples()}
        for k in (512,2048):
            for clock in ('first','end'):
                g,events=timeline(groups,actual,clock)
                base=run(g,events,k,1,'none')
                assert base['n']==len(v)
                check=[i for ts in g.values() for i in run_session(ts,Conf(limit=k))]
                assert sum(r['fwd'] for r in check)==base['forward'] and sum(r['p_add'] for r in check)==base['extra']
                for rate in [.1,.25,.5,1,2,5]:
                    def go(mode,thresh=0,setup=0,penalty=0):
                        u=run(g,events,k,rate,mode,thresh,setup,penalty=penalty)
                        assert u['forward']==base['forward'] and u['d']==base['d']
                        rows.append(dict(batch=batch,arm=arm,k=k,clock=clock,link=rate,setup_s=setup,mode=mode,
                                 thresh=thresh,penalty=penalty,avoidable=base['extra'],avoided=base['extra']-u['remaining'],
                                 coverage=1-u['remaining']/base['extra'],**u))
                    if clock=='first':
                        for j in (0,1000,4000,8000):go('demand',penalty=j)
                        go('none')
                    go('every')
                    for j in [256,512,1024,2048,4096,8192]:
                        go('lag',j);go('coalesce',j)
                    if rate in (.25,1):
                        for overhead in [.1,.5,1.0,2.0]:
                            go('every',setup=overhead);go('lag',1024,setup=overhead)
    write(rows,out,'prestage')
    m=pd.DataFrame(rows)
    print(m.query('batch=="pilot" and k==2048 and link==1 and setup_s==0 and mode!="coalesce" and penalty==0')[
         ['arm','clock','mode','thresh','local','p','lag','peak','avoidable','remaining','coverage','reverse','copies','done_PD','next_PD']].round(4).to_string(index=False))
if __name__=='__main__':main()