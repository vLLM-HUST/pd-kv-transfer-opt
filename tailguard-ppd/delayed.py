"""Causal request binding while a decode-only batch drains.

The dispatcher owns no GPU tensors and reads neither targets nor future turns.
Hold and rescue share the same admission and local scheduling code. Only
rescue may send a continuation to P while an existing reply is streaming.
"""
import asyncio
from collections import defaultdict
from time import time_ns

from placement import bytes_if_pd

NS=1_000_000_000


def choose(mode, k, n, context, now, active, sending):
    wire=bytes_if_pd(n,context)
    # At 1 Gbit/s, one byte costs eight ns on a free wire. This is an
    # exposure trigger, NOT a prediction of a request's remaining life.
    age=now-min(active.values()) if active else 0
    state=dict(bytes_est=wire,age_ns=age,streams=len(active),remote_pending=len(sending))
    if not active:
        return dict(state,local=True,why='first_on_D' if not k else 'free_local'),None
    if mode=='rescue' and k and not sending:
        remaining=8*wire-age
        if remaining<=0:
            return dict(state,local=False,why='age'),None
        return None,remaining/NS
    return None,None


class Delayed:
    methods={'hold','rescue'}
    def __init__(self,mode):
        assert mode in self.methods
        self.mode=mode
        self.gate=defaultdict(asyncio.Lock)
        self.active=defaultdict(dict)
        self.sent=defaultdict(set)
        self.changed=defaultdict(asyncio.Event)

    async def admit(self,k,f,d):
        i=(f['lane'],k)
        async with self.gate[d]:
            while True:
                now=time_ns()
                decision,timeout=choose(self.mode,k,f['input'],f['context'],now,
                    self.active[d],self.sent[d])
                if decision:
                    if not decision['local']:self.sent[d].add(i)
                    return dict(chosen=now,**decision)
                self.changed[d].clear()
                try:
                    await asyncio.wait_for(self.changed[d].wait(),timeout)
                except asyncio.TimeoutError:
                    pass

    def first(self,lane,k):
        d="D"+str(lane%2)
        i=(lane,k)
        assert i not in self.active[d]
        self.sent[d].discard(i)
        now=time_ns()
        self.active[d][i]=now
        self.changed[d].set()
        return now

    def finish(self,lane,k):
        d="D"+str(lane%2)
        del self.active[d][lane,k]
        now=time_ns()
        self.changed[d].set()
        return now


def verify(x):
    mode=x['cfg']['mode']
    assert mode in Delayed.methods and x['cfg']['phase']=='pipeline' and x['cfg']['rate']==1
    seen=defaultdict(dict)
    sent=defaultdict(set)
    ev=[]
    last={}
    for i,v in x['vs'].items():
        keys=['start','d_eligible','reserved','chosen','d_submit','notice','finished','end']
        times=[v[k] for k in keys]
        assert times==sorted(times)
        assert 0<=v['tokens'][0]-v['notice']<1e9
        l=v['features']['lane']
        if v['k']==0:assert v['local']
        for j,t in enumerate((v['chosen'],v['notice'],v['finished'])):
            ev.append((t,j,i))
    for t,j,i in sorted(ev):
        v=x['vs'][i]
        k=v['k']
        d=v['decode']
        if j==0:
            decision,_=choose(mode,k,v['input_tokens'],v['features']['context'],t,seen[d],sent[d])
            assert decision and all(v[key]==val for key,val in decision.items()),(i,decision)
            assert v['reserved']>=last.get(d,0)
            last[d]=v['reserved']
            if not v['local']:sent[d].add(i)
        elif j==1:
            sent[d].discard(i)
            seen[d][i]=t
        else:
            del seen[d][i]
    assert all(not group for groups in (seen,sent) for group in groups.values())
