"""Find missed *execution* steps, including work before a long token gap.

The endpoints are samples for the very same request. For each open interval
we count all forward steps on that replica, using native names, not a sample
of just the step that happened to end the interval.
"""
from collections import Counter,defaultdict
from evidence import ROOT, NS, read, records, batches, write, check


def inspect(folder):
    check(folder)
    arms=read(folder/'D.json')['arms']
    clients={a:list(records(folder/a/'client.jsonl.gz')) for a in arms}
    ids={r['id']:(a,r) for a,vs in clients.items() for r in vs if 'id' in r}
    api={r['d_id']:i for i,(_,r) in ids.items()}
    whole=next(iter(ids.values()))[1].get('whole_site')
    begin={a:next(r['window']for r in vs if 'window'in r) for a,vs in clients.items()}
    steps=defaultdict(list)
    schedules=defaultdict(list)
    for role in ('PD' if whole else 'D'):
        for e in records(folder/('events-'+role+'.jsonl.gz')):
            if e['event']=='schedule' and e['scheduled']:
                work={api[k.split('-0-')[0]]:v for k,v in e['scheduled'].items()}
                a,={ids[i][0]for i in work}
                schedules[a,e['instance']].append((e['ts_ns'],work,
                    [api.get(k.split('-0-')[0]) for k in e['running']]))
            if e['event']!='sample_step':continue
            work={api[k.split('-0-')[0]]:v for k,v in e['batch'].items()}
            a,={ids[i][0]for i in work}
            steps[a,e['instance']].append((e['step_ns'],e['begin'],work,e['requests']))
    for (a,side),group in sorted(steps.items()):
        group=sorted(group)
        ss=sorted(schedules[a,side],key=lambda v:v[0])
        assert [r[1]for r in ss]==[r[2]for r in group],(a,side)
        last={}
        cursor=Counter()
        for j,(t,b,work,sampled) in enumerate(group):
            for i in sampled:
                r=ids[i][1]
                k=cursor[i]
                if k and r['start']>=begin[a]:
                    prev=last[i]
                    assert prev<j
                    mid=group[prev+1:j]
                    assert all(i not in ww for _,_,ww,_ in mid)
                    gap=(t-group[prev][0])/1e6
                    user=(r['tokens'][k]-r['tokens'][k-1])/1e6
                    if mid or user>500 or gap>500:
                        skipped=Counter()
                        for end,start,ww,gen in mid:
                            for name,n in ww.items():skipped[name]+=n
                        top=max(skipped,key=skipped.get) if skipped else ''
                        yield dict(arm=a,instance=side,request=i,output_index=k,
                            client_ms=user,worker_gap_ms=gap,elapsed_from_window_s=(t-begin[a])/NS,
                            intervening_steps=len(mid),intervening_ms=sum(e-s for e,s,_,_ in mid)/1e6,
                            full4096=sum(sum(ww.values())==4096 for e,s,ww,_ in mid),
                            no_outputs=sum(len(gen)==0 for e,s,ww,gen in mid),
                            still_running=sum(i in run for _,_,run in ss[prev+1:j]),
                            other_ahead=sum(i in run and top in run and run.index(top)<run.index(i)
                                            for _,_,run in ss[prev+1:j]),
                            main_other=top,other_positions=skipped.get(top,0),end_step_tokens=sum(work.values()),
                            end_step_ms=(t-b)/1e6)
                last[i]=j
                cursor[i]+=1
        assert all(cursor[i]==len(ids[i][1]['tokens']) for i in cursor)


def main():
    rows=[]
    for d in batches()+batches(whole=True):
        names=read(d/'D.json')['arms']
        if not all(read(d/a/'config.json').get('design') in ('cold','warm')for a in names):continue
        rows.extend(inspect(d))
    rows.sort(key=lambda r:(r['arm'],-r['client_ms'],r['request']))
    write(ROOT/'study/starvation.csv',rows)
    print(len(rows),'intervals with a missed step or a gap over 500 ms')


if __name__=='__main__':main()
