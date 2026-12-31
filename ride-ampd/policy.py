"""AMPD §4. Times inside the policy are milliseconds, monotonic stamps ns."""
from collections import deque
from itertools import permutations
import random


def linear(points,x):
    pts=sorted((int(k),v) for k,v in points.items())
    if x<pts[0][0] or x>pts[-1][0]:
        raise ValueError((x,pts[0][0],pts[-1][0]))
    for k,y in pts:
        if x==k:return y
        if x<k:return v+(y-v)*(x-p)/(k-p)
        p,v=k,y


class Model:
    def __init__(self,data):
        self.data=data

    def pre(self,h,n,remote=False):
        if 'graphs' in self.data:
            # Measure physical steps, not logical conversation length.
            # D computes the predecessor token; P leaves the final input to D.
            take=n+int(h>0)-int(remote)
            if not (0<take<=self.data['max_take']):raise ValueError(take)
            cap=next(i for i in self.data['graphs'] if i>=take)
            return linear({k:v[str(cap)] for k,v in self.data['pre'].items()},h)
        return linear({k:linear(v,n) for k,v in self.data['pre'].items()},h)

    def kv(self,n,direction):
        return linear(self.data[direction],n)


class Window:
    def __init__(self,seconds):
        self.width=seconds*10**9
        self.values=deque()
        self.total=0

    def observe(self,stamp,duration):
        assert duration>=0 and (not self.values or self.values[-1][0]<=stamp)
        self.values.append((stamp,duration))
        self.total+=duration

    def read(self,now):
        while self.values and self.values[0][0]<=now-self.width:
            self.total-=self.values.popleft()[1]
        n=len(self.values)
        return [n,self.total/n/1e6 if n else 0.]


def choose(task,dest,workers,queues,stats,config,model):
    # Algorithm 1, lines 1–5. No pressure test before the P slack test.
    for p in workers:
        if stats[p][1]<=config['alpha']*config['ttft_ms']:
            return p,'ttft',{}
    if stats[dest][1]<=config['beta']*config['itl_ms']:
        return dest,'itl',{}
    # Eq. 1–2. Work already dispatched and queued KV are not in the sums.
    cost={}
    for j in [dest]+sorted(workers):
        pre=model.pre(task['hist'],task['add'],j!=dest)
        waiting=sum(model.pre(t['hist'],t['add'],j!=dest) for t in queues[j])
        up=model.kv(task['hist'],'history') if j!=dest else 0.
        down=model.kv(task['add'],'increment') if j!=dest else 0.
        cost[j]=dict(pre=pre,queue=waiting,history=up,increment=down,total=pre+waiting+up+down)
    return min(cost,key=lambda j:cost[j]['total']),'cost',cost


def reorder(queue,now,w,limit):
    """Mutate only the first w, commit the entire permutation, then dequeue."""
    top=queue[:w]
    assert top and w>=1
    best=-1
    scores=[]
    for order in permutations(range(len(top))):
        delayed=[idx for pos,idx in enumerate(order) if pos>idx]
        if any(top[i]['post']>=w for i in delayed):
            scores.append(None)
            continue
        elapsed=0.
        score=0
        for i in order:
            elapsed+=top[i]['pre']
            score+=(now-top[i]['enq'])/1e6+elapsed<=limit
        scores.append(score)
        if score>best:
            best,choice,moved=score,order,delayed
    before=[t['post'] for t in top]
    for i in moved:top[i]['post']+=1
    queue[:len(top)]=[top[i] for i in choice]
    return queue.pop(0),dict(at=now,head=[t['id'] for t in top],counters=before,order=choice,
                             scores=scores,score=best,delayed=moved)


class Coordinator:
    def __init__(self,cfg,model,mode):
        self.cfg=cfg
        self.mode=mode
        self.model=model
        self.rand=random.Random(cfg['route_seed'])
        self.bind={}
        self.q={k:[] for k in cfg['slots']}
        self.stats={k:Window(cfg['window_s']) for k in self.q}

    def admit(self,x,stamp,usage):
        sid=x['sid']
        if x['turn']==1:
            assert sid not in self.bind
            d=min(usage,key=lambda name:(usage[name]['usage'],name))
            if self.mode=='probe':d='D'+str(x['lane']%2)
            self.bind[sid]=(d,0,0)
        d,k,ctx=self.bind[sid]
        assert x['turn']==k+1 and ctx==x['history']
        self.bind[sid]=(d,k+1,x['n']+x['y'])
        t=dict(id=x['id'],hist=ctx,add=x['n']-ctx,post=0)
        stats={u:self.stats[u].read(stamp) for u in ('P0','P1',d)}
        order=['P0','P1']
        self.rand.shuffle(order)
        costs={}
        if self.mode=='ampd':
            assert self.model
            j,rule,costs=choose(t,d,order,self.q,stats,self.cfg,self.model)
        elif self.mode=='probe':
            j,rule=(d if x['local'] else 'P'+str(x['lane']//2)),'diagnostic'
        elif self.mode in ('pd','static'):
            j,rule=(d if self.mode=='static' and k else 'P'+d[1]),self.mode
        else:raise ValueError(self.mode)
        t['pre']=self.model.pre(ctx,t['add'],j!=d) if self.model else 0.
        info=dict(at=stamp,dest=d,worker=j,rule=rule,stats=stats,order=order,usage=usage,
                  costs=costs,pending={u:[z['id'] for z in q]for u,q in self.q.items()},**t)
        return t,info
