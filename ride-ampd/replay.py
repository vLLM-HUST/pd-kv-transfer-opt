"""Independent trace oracle. No calls to the scheduler or its prediction code."""
from collections import defaultdict,Counter
from itertools import permutations
from bisect import bisect_right
from math import isclose
from random import Random


def interpolate(points,position):
    keys=sorted(map(int,points))
    a=max(k for k in keys if k<=position)
    b=min(k for k in keys if k>=position)
    if a==b:return points[str(a)]
    return (points[str(a)]*(b-position)+points[str(b)]*(position-a))/(b-a)


def predict(model,route,worker):
    h=route['hist']
    n=route['add']+(h>0)-worker.startswith('P')
    cap=min(k for k in model['graphs'] if k>=n)
    return interpolate({k:v[str(cap)] for k,v in model['pre'].items()},h)


def replay(events,config,model,force=False,carry=False):
    tasks={e['rid']:e for e in events if e['event']=='route'}
    samples=defaultdict(list)
    for e in events:
        if e['event']!='feedback':continue
        t=tasks[e['rid']]
        stamps=e['times']
        if t['worker'].startswith('P'):
            samples[t['worker']].append((stamps[0],stamps[0]-t['received']))
        samples[t['dest']].extend((b,b-a)for a,b in zip(stamps,stamps[1:]))
    curves={}
    for j,values in samples.items():
        x,y=[],[0]
        for at,v in sorted(values):
            x.append(at)
            y.append(y[-1]+v)
        curves[j]=(x,y)
    queues={j:[]for j in config['slots']}
    counters=Counter()
    rng=Random(config['route_seed'])
    bound={}
    moves=[]
    limit=config['ttft_ms']
    w=config['w']
    for e in events:
        if e['event'] not in ('route','pop'):continue
        j,now,rid=e['worker'],e['at'],e['rid']
        if e['event']=='route':
            d=e['dest']
            assert e['pending']==queues
            assert set(e['stats'])=={'P0','P1',d}
            for u,(n,v) in e['stats'].items():
                x,y=curves.get(u,([],[0]))
                a=bisect_right(x,now-config['window_s']*10**9)
                b=bisect_right(x,now)
                expected=(y[b]-y[a])/max(b-a,1)/1e6
                if b==a and b and carry:expected=(y[b]-y[b-1])/1e6
                assert n==b-a and isclose(v,expected)
            if e['turn']==1:
                mem=e['usage']
                assert set(mem)=={'D0','D1'} and all(x['ns']<=now and 0<=x['usage']<=1 for x in mem.values())
                if not force:assert d==min(mem,key=lambda k:(mem[k]['usage'],k))
                bound[e['key']]=d
            assert d==bound[e['key']]
            order=['P0','P1']
            rng.shuffle(order)
            assert e['order']==order
            if force:
                assert e['rule']=='diagnostic'
            else:
                eligible=[p for p in order if e['stats'][p][1]<=config['alpha']*limit]
                if eligible:
                    assert (e['rule'],j,e['costs'])==('ttft',eligible[0],{})
                elif e['stats'][d][1]<=config['beta']*config['itl_ms']:
                    assert (e['rule'],j,e['costs'])==('itl',d,{})
                else:
                    assert e['rule']=='cost'
                    candidates={}
                    for u in (d,'P0','P1'):
                        cost=dict(pre=predict(model,e,u),queue=sum(predict(model,tasks[z],u)for z in queues[u]),
                                  history=interpolate(model['history'],e['hist']) if u!=d else 0.,
                                  increment=interpolate(model['increment'],e['add']) if u!=d else 0.)
                        candidates[u]=cost['total']=sum(cost.values())
                        assert all(isclose(v,e['costs'][u][k]) for k,v in cost.items())
                    assert j==min(candidates,key=candidates.get)
            assert isclose(e['pre'],predict(model,e,j))
            queues[j].append(rid)
            continue
        q=queues[j]
        top=q[:w]
        assert e['head']==top and e['counters']==[counters[z] for z in top]
        options=list(permutations(top))
        def score(seq):
            if any(counters[z]>=w and seq.index(z)>top.index(z)for z in seq):return None
            return sum((now-tasks[z]['enq'])/1e6+sum(predict(model,tasks[a],j)
                       for a in seq[:k+1])<=limit for k,z in enumerate(seq))
        scores=list(map(score,options))
        best=max(v for v in scores if v is not None)
        win=options[scores.index(best)]
        assert scores==e['scores'] and e['score']==best and win==tuple(top[i]for i in e['order'])
        delayed=[i for i,z in enumerate(top) if win.index(z)>i]
        assert e['delayed']==delayed
        for i in delayed:
            counters[top[i]]+=1
            assert counters[top[i]]<=w
        moves.append(dict(id=rid,worker=j,depth=len(q),head=' '.join(top),chosen=' '.join(win),
                         baseline=scores[0],score=best,changed=int(list(win)!=top),overtake=int(top[0]!=rid),
                         protected=scores.count(None),max_post=max(counters.values(),default=0)))
        q[:len(top)]=win
        assert rid==q.pop(0)
    assert not any(queues.values()) and len(moves)==len(tasks)
    return moves
