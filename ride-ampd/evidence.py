"""Read private-free traces. Check the actual worker, page and payload contracts."""
from collections import Counter,defaultdict
from pathlib import Path
from statistics import mean,median
import json,gzip

BYTES=196608

def read(d):
    d=Path(d)
    def lines(name):
        with gzip.open(d/(name+'.jsonl.gz')) as f:return [json.loads(l) for l in f]
    return lines('requests'),lines('events'),json.loads((d/'case.json').read_bytes())

def index(events):
    ix=defaultdict(lambda:defaultdict(list))
    for e in events:ix[e['rid']][e['event']].append(e)
    return ix

def clocks(d,rows):
    raw=memoryview(gzip.decompress((Path(d)/'times.u64.gz').read_bytes())).cast('Q')
    t={}
    start=0
    for r in rows:
        end=start+r['out']
        a=t[r['id']]=raw[start:end]
        assert a[0]==r['first'] and a[-1]==r['last'] and all(x<=y for x,y in zip(a,a[1:]))
        start=end
    assert start==len(raw)
    return t

def audit(d):
    rows,ev,m=read(d)
    t=clocks(d,rows)
    ix=index(ev)
    state=m['status']
    assert state['errors']==state['inflight']==sum(state['pending'].values())==0
    assert state['requests']==len(rows)==len({r['id'] for r in rows})
    assert all(e['event'] not in ['wire_error','error','expired'] for e in ev)
    assert {r['id']for r in rows}=={e['rid']for e in ev if e['event']=='route'}
    counts=Counter()
    batches={}
    work=Counter()
    for e in ev:
        if e['event']!='batch':continue
        assert 0<e['ms']<60000 and e['schedule']<=e['enter']<=e['begin']<=e['returned']<=e['ns']
        for rid in e['dec']:counts[rid,e['inst']]+=1
        for rid in e['pf']:
            assert (rid,e['inst']) not in batches
            batches[rid,e['inst']]=e
        work[e['inst']]+=e['nt']
    ordered=defaultdict(list)
    sent=Counter()
    used=Counter()
    chains={}
    for r in sorted(rows,key=lambda x:x['begin']):
        rid=r['id']
        e=ix[rid]
        route,=e['route']
        d0,j=route['dest'],route['worker']
        xfer=j!=d0
        dest={d0,j}
        assert d0.startswith('D') and (not xfer or j.startswith('P'))
        k,n,y=r['turn'],r['n'],r['out']
        h=max(0,r['hist']-1)
        assert r['ok'] and y==r['target'] and n==r['hist']+r['add']
        assert (route['hist'],route['add'],route['turn'])==(r['hist'],r['add'],k)
        assert r['begin']<=route['received']<=route['at']<=route['enq']<=e['pop'][0]['at']
        assert len(e['pop'])==len(e['submit'])==len(e['dto'])==1
        assert len(e['pdone'])==int(xfer)
        assert len(e['pull'])==int(xfer and h>0)
        assert len(e['pin'])==int(route['keep']) and len(e['unpin'])==int(h>0)
        key=route['key']
        if k==1:
            assert h==0 and key not in chains
        else:
            prev,owner=chains.pop(key)
            assert prev['turn']+1==k and prev['end']<=r['begin'] and owner==d0
            assert prev['joined']==r['prefix'] and e['unpin'][0]['h']==h
        if route['keep']:
            chains[key]=r,d0
            p=e['pin'][0]
            assert p['h']==n+y-1 and p['joined']==r['joined'] and p['inst']==d0
        fb,=e['feedback']
        assert fb['joined']==r['joined'] and len(fb['times'])==y
        assert all(a<=b for a,b in zip(fb['times'],t[rid]))
        assert counts.pop((rid,d0),0)==y-1
        assert len(e['finish'])==len(e['step'])==len(dest)
        assert {a['inst'] for a in e['finish']}=={a['inst'] for a in e['step']}==dest
        for f in e['finish']:
            assert f['status']=='FINISHED_LENGTH_CAPPED' and f['outputs']==(y if f['inst']==d0 else 1) and not f['preemptions']
        assert len(e['pause'])==int(not xfer)
        for s in e['step']:
            a=s['inst']
            b=batches.pop((rid,a))
            assert s['last'] and s['start']==s['apc']+s['ext'] and s['take']+s['start']==s['n']
            if a==j:
                assert not b['dec'] and b['pf']==[rid] and b['nt']==s['take']
                assert e['submit'][0]['ns']<=b['schedule']
                ordered[j].append((b['schedule'],rid))
            if a==d0:
                assert s['apc']==h//128*128 and s['n']==n
                assert s['start']==(n-1 if xfer else h)
            else:
                assert s['apc']==0 and s['n']==n-1 and s['start']==h
            work[a]-=s['take']
        assert len(e['tail'])==int(h%128>0)
        if h%128:
            tail=e['tail'][0]
            assert (tail['start'],tail['end'],tail['inst'])==(h//128*128,h,d0)
            if m['op'] in ('probe','numerical','overlap','concurrent'):assert tail['checked']
        paths=[]
        if xfer:
            if h:paths.append((d0,j,0,h))
            paths.append((j,d0,h,n-1))
        for name in ('stage','send','recv','load'):assert len(e[name])==len(paths),(rid,name)
        for src,dst,lo,hi in paths:
            stage,=[v for v in e['stage'] if v['inst']==src]
            send,=[v for v in e['send'] if v['inst']==src]
            recv,=[v for v in e['recv'] if v['inst']==dst]
            load,=[v for v in e['load'] if v['inst']==dst]
            size=(hi-lo)*BYTES
            assert (stage['wire_start'],stage['wire_end'])==(load['start'],load['end'])==(lo,hi)
            assert stage['size']==size==send['size']==recv['size']==load['copied']*BYTES
            assert (send['src'],send['dst'],send['lo'],send['hi'])==(src,dst,lo,hi)
            assert send['rate']==10**9 and send['ns']>=send['due']
            assert e['pop'][0]['at']<=stage['begin']<=stage['ns']<=send['begin']
            assert recv['queued']<=send['begin'] and recv['end']<=load['begin']<=load['ns']
            if src==d0:
                assert e['pop'][0]['at']<=e['pull'][0]['ns']<=recv['queued']<=recv['end']<=e['submit'][0]['ns']
                assert load['ns']<=e['pdone'][0]['ns']
            else:assert e['pdone'][0]['ns']<=recv['queued']<=recv['end']<=e['dto'][0]['ns']
            if m['op'] in ('probe','numerical','overlap','concurrent'):
                assert send['sha'] and send['sha']==recv['sha']==load['checked']
            sent[src[0]]+=size
            used[dst]+=load['copied']
    assert not chains and not counts and not batches and not any(work.values())
    assert sum(sent.values())==sum(used.values())*BYTES==sum(x['size']for x in ev if x['event']=='send')
    for j,items in ordered.items():
        order=[x['rid'] for x in ev if x['event']=='pop' and x['worker']==j]
        assert order==[r for _,r in sorted(items)],j
    if m['op']=='probe':
        r={x['id']:x for x in rows}
        assert len(m['checks'])==11
        for c in m['checks']:
            x,y=r[c['rid']],r[c['reference']]
            assert x['prompt']==y['prompt']
            if x['answer']!=y['answer']:
                assert x['id'].endswith('-subpage-1') and c['equal']==0
                control=Path(d).parent/m.get('control','exact01')
                audit(control)
                ref,_,_=read(control)
                assert all(v['prompt']==x['prompt'] and v['answer']==(
                    y['answer'] if '-unsplit' in v['id'] else x['answer']) for v in ref if v['n']==29)
            else:assert c['equal']==8
    if m['op']=='numerical':
        out={x['id']:x for x in rows}
        assert len(m['scores'])==12
        for i in range(0,12,3):
            cold,wire,split=m['scores'][i:i+3]
            a,b,c=[out[x['rid']] for x in (cold,wire,split)]
            assert a['prompt']==b['prompt']==c['prompt']
            assert b['answer']==c['answer'] and wire['ranked']==split['ranked']
            assert cold['ranked'][0][1]==cold['ranked'][1][1]
            assert set(z[0] for z in cold['ranked'][:2])==set(z[0] for z in wire['ranked'][:2])
    return dict(arm=m['arm'],completed=len(rows),output=sum(x['out']for x in rows),
                history_bytes=sent['D'],increment_bytes=sent['P'])

if __name__=='__main__':
    import sys
    for path in sys.argv[1:]:print(audit(path))
