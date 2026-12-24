"""Join closed-loop client, scheduler, worker, APC, sender and two-rank feedback.

One request's prompt work is measured up to and including its first sample.
A D that receives a remote handoff normally schedules exactly one prompt token.
"""
from collections import Counter, defaultdict
from pathlib import Path
import csv
import hashlib
import gzip
import json
import math
from statistics import mean

NS=10**9
ROOT=Path(__file__).resolve().parents[1]/"results"/"2026-12-24-ppd-2p2d"


def records(file):
    with gzip.open(file) as f:
        yield from map(json.loads,f)


def read(file):
    return json.loads(file.read_bytes())


def serialize(file, data):
    file.parent.mkdir(exist_ok=True,parents=True)
    file.write_bytes((json.dumps(data,ensure_ascii=False,allow_nan=False,indent=2)+'\n').encode())


def write(file, rows):
    file.parent.mkdir(exist_ok=True,parents=True)
    fields=dict.fromkeys(k for row in rows for k in row)
    with file.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(fields),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def quant(x,p):
    """Nearest-rank empirical quantile, including the maximum for p=1."""
    a=sorted(x)
    return a[max(0,math.ceil(p*len(a))-1)] if a else None


def area(iv):
    end=total=0
    for a,b in sorted(iv):
        assert a<=b
        total+=max(0,b-max(end,a))
        end=max(end,b)
    return total/NS


def payload(e):
    return sum(e[k] for k in ('attention','conv','recurrent'))


def batches(base=ROOT,*,whole=False):
    # Whole-request dispatch has no PD connector and a different join: a P
    # worker can generate the entire response. Verified by replicas.py.
    selected=[]
    for f in (base/'raw').glob('*/D.sha256'):
        if not f.with_name('P.sha256').exists():continue
        modes={read(f.parent/a/'config.json')['mode'] in ('replicas','whole_p','mirror')
               for a in read(f.parent/'D.json')['arms']}
        assert len(modes)==1
        if whole in modes:selected.append(f.parent)
    return sorted(selected)


def check(folder):
    for role in 'PD':
        for row in (folder/(role+'.sha256')).read_text().splitlines():
            h,p=row.split()
            assert h==hashlib.sha256((folder/p).read_bytes()).hexdigest(),(folder,p)
    assert read(folder/'D.json')['arms']==read(folder/'P.json')['arms']


def load(folder):
    check(folder)
    names=read(folder/'D.json')['arms']
    clients={a:list(records(folder/a/'client.jsonl.gz')) for a in names}
    calls={r['id']:r for rows in clients.values() for r in rows if 'id' in r}
    assert len(calls)==sum('id' in r for l in clients.values() for r in l)
    api={r[k]:rid for rid,r in calls.items() for k in ('p_id','d_id') if k in r}
    assert len(api)==len(calls)+sum(not v['local'] for v in calls.values())
    def key(s):
        return api.get(s.split('-0-')[0])
    shards=defaultdict(dict)
    sched=defaultdict(list)
    work=defaultdict(list)
    samples=defaultdict(list)
    p_samples=Counter()
    apc={}
    steps=[]
    for role in 'PD':
        fb=list(records(folder/('feedback-'+role+'.jsonl.gz')))
        targets={i for i,v in calls.items() if role=='D' or not v['local']}
        mult=Counter((e['request_id'],e['rank']) for e in fb)
        assert set(mult)=={(i,k) for i in targets for k in (0,1)}
        assert all(mult[i,0]==mult[i,1] for i in targets)
        if role=='D':
            assert len(fb)==2*len(targets)
        for e in fb:
            r=calls[e['request_id']]
            assert e['instance']==role+r['decode'][-1] and e['rank'] in (0,1)
            assert e['all_consumed_tokens_match'] and not e['input_token_mismatches']
            assert e['input_tokens_checked']==(r['target_tokens']-1 if role=='D' else 0),e
        for e in records(folder/('events-'+role+'.jsonl.gz')):
            typ=e['event']
            inst=e['instance']
            assert inst[0]==role
            if typ in ('queued','restored','received','sent'):
                rid=key(e['request'])
                assert rid and not calls[rid]['local'] and inst[1]==calls[rid]['decode'][1]
                g=shards[rid,e['rank']]
                assert typ not in g
                g[typ]=e
            elif typ=='schedule':
                for req,n in e['scheduled'].items():
                    i=key(req)
                    assert i in calls
                    sched[i,role].append((e['ts_ns'],n))
            elif typ=='apc' and role=='D':
                i=key(e['request'])
                assert i not in apc and i in calls
                apc[i]=e
            elif typ=='sample_step':
                batch={key(req):n for req,n in e['batch'].items()}
                for i,n in batch.items():
                    assert i in calls
                    work[i,role].append((e['step_ns'],n))
                if role=='D':
                    for i in e['requests']:
                        assert i in batch and calls[i]['decode']==inst
                        samples[i].append(e['step_ns'])
                    steps.append((inst,e['begin'],e['step_ns'],batch,e['requests']))
                else:
                    assert all(i in batch for i in e['requests'])
                    p_samples.update(e['requests'])
            elif typ=='sparse_release':
                assert key(e['request']) in calls
                assert 0<e['count']<=e['exclusive_stop']<=(e['processed']-1)//2048
            elif typ not in ('layout','lookup','apc','dram','state_page','state_get','forward_state','end_saved','end_loaded','session_put','session_get'):
                raise ValueError(typ)
        if role=='P':
            # P can be preempted and issue the single-token step twice.
            # Require a per-rank receipt for every sample, but only one actual
            # handoff for the request. Keep all P work in the denominator.
            assert p_samples==Counter({i:mult[i,0] for i in targets})
    for i,r in calls.items():
        assert r['state']=='done' and len(r['tokens'])==r['target_tokens']==len(samples[i]),i
        assert r['k'] or not r['local'] or r['why']=='first_on_D'
        assert r['local']==('p_id' not in r)
        assert r['tokens']==sorted(r['tokens']) and r['start']<=r['tokens'][0]<=r['tokens'][-1]<=r['end']
        s=samples[i]
        assert s==sorted(s)
        assert all(a<=b for a,b in zip(s,r['tokens'])),i
        assert i in apc
        for role in 'PD':
            scheduled=[n for t,n in sched[i,role]]
            executed=[n for t,n in work[i,role]]
            assert executed==scheduled,(i,role,executed[:5],scheduled[:5],sum(executed),sum(scheduled))
        w=work[i,'D']
        assert [t for t,n in w[-len(s):]]==s and all(n==1 for t,n in w if t>s[0]),i
        if not r['local']:
            assert work[i,'P'] and (i,0) in shards and (i,1) in shards
        else:
            assert not work[i,'P'] and not any((i,k) in shards for k in (0,1))
    ret={}
    for a,rows in clients.items():
        cfg=read(folder/a/'config.json')
        vs={v['id']:v for v in rows if 'id' in v}
        assert all(i.startswith(a+'-') for i in vs)
        window,=[r['window'] for r in rows if 'window' in r]
        start,=[r['start_all'] for r in rows if 'start_all' in r]
        ss=[e for e in steps if any(i in vs for i in e[3])]
        assert all(all(i in vs for i in e[3]) for e in ss)
        rqs={}
        for i,v in vs.items():
            f=v['features']
            s=samples[i]
            w=work[i,'D']
            p=sum(n for _,n in work[i,'P'])
            d=sum(n for t,n in w if t<=s[0])
            assert 1<=d<=v['input_tokens'],(i,d,v['input_tokens'])
            cut=v.get('cut')
            if cut is not None:
                assert not v['local'] and v.get('p_digest')
                assert 0<cut<v['input_tokens']-1 and cut==(v['input_tokens']-1)//2048*2048
                assert d==v['input_tokens']-cut,(i,d,cut)
            elif not v['local']:assert d==1,(i,d)
            y=v['target_tokens']
            r=apc[i]
            b=0
            tx=dict(rate=None,attn=0,state_bytes=0,hbm=0,hits=0,queued=None,
                    ready=None,wait_ms=None,handoff_ms=None,rx=[])
            if not v['local']:
                gs=[shards[i,k] for k in range(2)]
                assert all(set(g)=={'queued','restored','received','sent'} for g in gs)
                q=min(g['queued']['ts_ns'] for g in gs)
                ready=max(g['received']['ts_ns'] for g in gs)
                assert ready<=s[0]
                rates=set()
                for g in gs:
                    recv,send=g['received'],g['sent']
                    assert recv['variant']==send['variant']=='stream'
                    assert all(recv[k]==send[k] for k in ('attention','recurrent','conv'))
                    rates.add(send['rate'])
                    assert q<=g['restored']['get_start']<=recv['start']<=recv['first']<=recv['received']<=recv['ts_ns']
                    b+=payload(recv)
                    tx['rx'].append((recv['first'],recv['received']))
                    tx['attn']+=recv['attention']
                    tx['hits']+=g['restored']['hits']
                rate,=rates
                tx.update(rate=rate,state_bytes=b-tx['attn'],queued=q,ready=ready,
                          hbm=min(g['queued']['hbm_tokens'] for g in gs),
                          wait_ms=(max(g['restored']['get_start'] for g in gs)-q)/1e6,
                          handoff_ms=(ready-q)/1e6)
                if cut and not v['k']:
                    assert tx['hbm']==0 and tx['hits']==0 and p==cut,(i,p,cut)
                    assert tx['attn']==cut//2048*41943040 and tx['state_bytes']==64389120
            gaps=[(b-a)/1e6 for a,b in zip(v['tokens'],v['tokens'][1:])]
            tp=(v['end']-v['tokens'][0])/1e6/(y-1) if y>1 else None
            rqs[i]=dict(arm=a,lane=f['lane'],k=v['k'],decode=v['decode'],local=v['local'],
                reason=v['why'],n=v['input_tokens'],y=y,ctx=f['context'],append=f['append'],
                p_samples=p_samples[i],
                edit=f['edited'],p=p,d=d,fa=r['hits'][0],ssm=min(r['hits'][1:]),
                selected=r['selected'],d_reused=v['input_tokens']-d if v['local'] else None,
                chunks=len(w)-len(s)+1,bytes=b,ttft_ms=(v['tokens'][0]-v['start'])/1e6,
                tpot_ms=tp,worst_ms=max(gaps,default=0),
                latency_ms=(v['end']-v['start'])/1e6,
                start=v['start'],end=v['end'],first=s[0],last=s[-1],cut=cut,**tx)
        ret[a]=dict(cfg=cfg,vs=vs,rqs=rqs,window=window,start=start,
                    samples={i:samples[i] for i in vs},steps=ss)
    return ret
