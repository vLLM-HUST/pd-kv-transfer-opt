"""Verify both TP ranks, including exact state lifetimes. No clock join across hosts."""
from collections import Counter,defaultdict
from statistics import mean
from evidence import ROOT,records,read,load,write,serialize,batches,quant,NS
from analyze import summary,verify_numeric,verify_cal,concurrency


def events(folder,arms):
    data=defaultdict(list)
    for role in 'PD':
        api={r[role.lower()+'_id']:i for a in arms.values() for i,r in a['vs'].items()
             if role.lower()+'_id' in r}
        for e in records(folder/f'events-{role}.jsonl.gz'):
            if e['event'] not in ('session_put','session_get'):continue
            i=api[e['request'].split('-0-')[0]]
            assert e['rank'] in (0,1) and e['instance'].startswith(role)
            assert e['begin']<=e['ts_ns']
            data[i,role].append(e)
    return data


def inspect(folder,x,ev):
    saved={}
    history={}
    totals=Counter()
    cross={}
    formal=x["cfg"]["mode"]!="correctness"
    output=[]
    for i,r in sorted(x['rqs'].items(),key=lambda t:t[1]['start']):
        v=x['vs'][i]
        if v['why']=='full_reference':
            assert r['d']==r['n']
            continue
        lane=r['lane']
        route='D' if r['local'] else 'P'
        prior=history.get(lane,'')
        history[lane]=route
        row=dict(id=i,lane=lane,k=r['k'],transition=prior+route,logical=r['append'],
                 common=r['ctx'],input=r['n'],P=r['p'],D=r['d'],extra=r['p']+r['d']-r['append'],
                 fa=r['fa'],ssm=r['ssm'],bytes=r['bytes'])
        for role in 'PD':
            if role=='P' and r['local']:continue
            resume=v[role+'_resume']
            seq=sorted(ev[i,role],key=lambda e:e['begin'])
            gets=[e for e in seq if e['event']=='session_get']
            puts=[e for e in seq if e['event']=='session_put']
            need=[r['n']-1]
            if role=='D':need.append(r['n']+r['y']-1)
            assert {(e['boundary'],e['rank']) for e in puts}=={(b,k) for b in need for k in range(2)},i
            repeat=role=='P' and len(gets)>2
            if repeat:
                assert len(gets)==4 and resume
                row['P_loads']=len(gets)//2
            if repeat:
                assert (not gets)==(not resume) and len(gets)%2==0
            else:
                assert len(gets)==2*int(bool(resume)),(i,role,len(gets),resume)
            assert len(puts)==2*len(need),(i,role,len(puts))
            if gets:
                assert {e['rank'] for e in gets}=={0,1}
                assert all(n%2==0 for n in Counter(e['hbm'] for e in gets).values())
                assert resume<=r['ctx']
                if repeat:
                    assert r['n']-resume<r['p']+r['d']
                else:
                    assert r['n']-resume==r['p']+r['d'],(i,resume,r['n'],r['p'],r['d'])
                row['hbm']=gets[0]['hbm']
                row['restored_full_pages']=resume//2048-gets[0]['hbm']//2048
            row[role+'_resume']=resume
            checked=0
            for e in seq:
                n=e['boundary']
                key=(role,lane,e['rank'],n,e['tag'])
                if formal:assert 'hashes' not in e
                totals['packed_calls']+=int(e.get('packed',False))
                if not e['bytes']:
                    assert e['event']=='session_put' and key in saved
                    continue
                assert e['pages']>=1 and e['bytes']==32194560+20971520*e['pages']
                if e['event']=='session_put':
                    saved[key]=e
                    if 'hashes' in e and not r['local'] and n==r['n']-1:
                        # Same handoff on corresponding TP ranks. Complete KV pages
                        # can have separate owners, but the handoff tail is sent.
                        z=(i,e['rank'])
                        tail={k:v for k,v in e['hashes'].items() if k.split('/')[-1]==str((n-1)//2048)}
                        if role=='P':cross[z]=tail
                        else:
                            assert cross[z]==tail and len(tail)==7,(z,set(tail),set(cross[z]))
                            totals['cross_checked']+=len(tail)
                    continue
                old=saved[key]
                assert old['ts_ns']<=e['begin'] and n==resume
                assert e['pages']==(n+2047)//2048-e['hbm']//2048
                if x['cfg'].get('audit'):
                    dig=e['hashes']
                    assert len(dig)==e['pages']+6
                    assert Counter(k.split('/')[0]for k in dig)==dict(kv=e['pages'],conv=3,recurrent=3)
                    for k,h in dig.items():
                        # An immutable attention page may have been written on a prior turn.
                        if k in old['hashes']:
                            assert old['hashes'][k]==h,(i,k)
                        else:
                            assert k.startswith('kv/') and any(o.get('hashes',{}).get(k)==h
                                for (s,j,tp,_,_),o in saved.items()if (s,j,tp)==key[:3] and o['ts_ns']<old['begin'])
                        checked+=1
            row[role+'_checked']=checked
            for name,z in [('put',puts),('get',gets)]:
                row[role+'_'+name+'_B']=sum(e['bytes'] for e in z)
                by_rank=[[e for e in z if e['rank']==k] for k in (0,1)]
                row[role+'_'+name+'_ms']=sum(max(e['ts_ns']-e['begin'] for e in pair)/1e6
                                             for pair in zip(*by_rank,strict=True))
                totals[role+'_'+name]+=len(z)//2
                totals[role+'_'+name+'_B']+=row[role+'_'+name+'_B']
            totals[role+'_checked']+=checked
        row['reason']=reason(row,r)
        output.append(row)
    return output,dict(totals)


def reason(row,r):
    if not row['k']:return 'cold'
    if row['extra']==0:return 'exact'
    if row['extra']<0:return 'cross_prefix'
    if row['transition']=='DP':return 'unseen_at_P'
    if row.get('P_loads',0)>1:return 'rescheduled'
    if row['logical']==23729 and row['common']==2410:return 'edited_history'
    if r['arm'].startswith('scg') or r['arm'] in ('checkScFinal','checkPackFull'):return 'unprocessed_history'
    if r['arm']=='checkScSplit':return 'cold_reference'
    return 'investigate'


def audit(folder):
    arms=load(folder)
    ev=events(folder,arms)
    rows=[]
    out={}
    for a,x in arms.items():
        detail,counts=inspect(folder,x,ev)
        rows.extend(detail)
        m=x['cfg']['mode']
        if m=='correctness':
            nums=verify_numeric(x,read(folder/a/'extra.json'))
            counts.update(greedy=sum(r['tokens']for r in nums),diff=sum(r['different']for r in nums))
            assert all(r['zeros']==r['ref_zeros']<r['tokens'] for r in nums)
            counts['paired_zero_tokens']=sum(r['zeros'] for r in nums)
            if x['cfg'].get('parallel_clients'):
                assert all(x['rqs'][r['id']]['n']==r['prompt'] for r in nums)
                counts['peak']=concurrency([x['rqs'][r['id']] for r in nums])
                counts['per_turn']=[]
                for k in range(x['cfg']['turns']):
                    v=[r for r in nums if r['k']==k]
                    assert len(v)==x['cfg']['parallel_clients']
                    counts['per_turn'].append(dict(k=k,positions=sum(r['tokens'] for r in v),
                        disagree=sum(r['different'] for r in v),
                        affected=sum(bool(r['different']) for r in v)))
        elif m=='profile':
            verify_cal(a,x,read(folder/a/'result.json'))
        else:
            counts.update(summary(a,x,'main'))
            counts['reasons_work']=dict(Counter(r['reason']for r in detail))
        out[a]=counts
    return rows,out


if __name__=='__main__':
    for folder in batches():
        if not any(read(folder/a/'config.json').get('cache_v2')for a in read(folder/'D.json')['arms']):continue
        rows,out=audit(folder)
        print(folder.name,out)
        write(ROOT/'study/session'/f'{folder.name}.csv',rows)
        serialize(ROOT/'study/session'/f'{folder.name}.json',out)
