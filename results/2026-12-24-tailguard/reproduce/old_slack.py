"""How much of a full early tail fits if all old pull / receipt intervals stay reserved?
No expansion after moving a byte, no reuse of old service. Fixed historical exposure only.
"""
import sys,bisect
from pathlib import Path
from collections import defaultdict,Counter
import pandas as pd,numpy as np
from early_pull import records,TAIL
def ledger(g,kind='pull',prep=0,milli=1000,mode='head'):
    events=[];rank={};send={};paid=Counter();owners={};q=defaultdict(list)
    need=TAIL*4000
    for j,x in enumerate(g):
        for i,v in enumerate(x.rank):
            key=j,i
            start,end={'pull':(v.pull_ns,v.received_ns),'first':(v.first_ns,v.received_ns),
                       'whole':(v.get_ns,v.ready_ns)}[kind]
            events.extend([(int(v.queued_ns+prep*1e6),'queue',key),(v.pull_ns,'due',key),
                       (start,'start',key),(end,'end',key)])
            rank[key]=x.r.decode,i
            send[key]=v.queued_ns+int(prep*1e6)
    events.sort()
    left=events[0][0];busy=set();past=set()
    hist={};total=overlap=eligible=0;schedule=[]
    def free(t):
        k=bisect.bisect_right(ends,t)
        p=clocks[k]
        if k<len(ends):p+=max(0,t-starts[k])
        return p
    periods=[]
    for u,act,key in events:
        if u>left:
            dt=u-left;total+=dt
            if not busy:
                periods.append((left,u))
                if any(q.values()):eligible+=dt
                t=left*milli
                while t<u*milli:
                    candidates=[k for h in q.values() for k in (h[:1] if mode=='head' else h) if paid[k]<need]
                    if not candidates:break
                    pick=min(candidates,key=lambda i:(send[i],i))
                    amount=min(u*milli-t,need-paid[pick]);paid[pick]+=amount
                    schedule.append((pick[0],pick[1],t,t+amount))
                    t+=amount
            else:overlap+=dt
        stream=q[rank[key]]
        if act=='queue' and key not in past:stream.append(key)
        if act=='due':
            past.add(key)
            if key in stream:stream.remove(key)
        if act=='start':busy.add(key)
        if act=='end':busy.remove(key)
        left=u
    assert not any(q.values()) and not busy
    starts=[a for a,b in periods];ends=[b for a,b in periods]
    clocks=[0]
    for a,b in periods:clocks.append(clocks[-1]+b-a)
    assert clocks[-1]+overlap==total
    # Relative to a dedicated pipe which is usable only in uncovered intervals.
    states=[]
    for j,x in enumerate(g):
        ab=sorted((free(send[j,k])*milli,free(v.pull_ns)*milli) for k,v in enumerate(x.rank))
        (r,d),(u,e)=sorted(ab,key=lambda a:a[1])
        ok=(r+need<=d and u+need<=e and min(r,u)+2*need<=e)
        n=[paid[j,k] for k in [0,1]]
        both=min(n)==need
        assert not both or ok
        states.append(dict(id=x.id,bytes=x.r.wire_B,lost=x.lost,possible=int(ok),fully=int(both),early=sum(n)/8000))
    tab=pd.DataFrame(states)
    metrics=dict(duration_s=total/1e9,union_s=overlap/1e9,available_s=clocks[-1]/1e9,queued_s=eligible/1e9,
             early_GB=tab.early.sum()/1e9,independent=tab.possible.sum(),sent=tab.fully.sum(),
             single_both=tab[tab.bytes==TAIL].fully.sum(),possible_steps=tab[tab.possible==1].lost.sum(),
             single_steps=tab[(tab.bytes==TAIL)&(tab.fully==1)].lost.sum())
    assert tab.early.sum()*8000<=eligible*milli+1
    return metrics,tab,schedule
def main(folder):
    out=[];d=[];tr=[]
    for s,a,g in records(folder):
        base=1000 if a=='B' else 5000
        check=877 if a=='B' else 1805
        for r,p in [(base,0),(base,300),(check,300)]:
            for kind in ['first','pull','whole']:
                for mode in ['head','any']:
                    tag=dict(series=s,arm=a,rate=r/1000,prep=p,busy=kind,mode=mode)
                    v,w,u=ledger(g,kind,p,r,mode)
                    out.append(tag|v)
                    if kind=='pull' and mode=='head' and p==0:
                        d.append(w.assign(**tag))
                        for j,k,b,e in u:tr.append(dict(**tag,id=g[j].id,rank=k,begin=b,end=e))
    f=pd.DataFrame(out)
    for n,x in [('summary',f),('events',pd.concat(d)),('segments',pd.DataFrame(tr))]:
        x.to_csv(folder/f'prior_{n}.csv',index=False)
    print(f[(f.series=='pilot')&(f.arm=='B')].round(3).to_string(index=False))
if __name__=='__main__':main(Path(sys.argv[1]))
