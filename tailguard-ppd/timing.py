"""Attribute the first-token/stream tradeoff to batches and real device modes.

No intervals from distinct devices are credited to one another. A token's
exposure is measured between two actual sampling times, not inferred from
the prompt length. For a pure prefill-to-last schedule check that no request
has started generating when a >1 position prefill runs on its worker.
"""
from collections import defaultdict
from statistics import mean,median
from evidence import ROOT, NS, load, read, records, batches, quant, write


def timing(folder, x, a, desc):
    req={i:r for i,r in x['rqs'].items() if r['start']>=x['window']}
    vs=x['vs']
    phase=x['cfg'].get('phase','native')
    head=dict(arm=a,phase=phase,budget=x['cfg'].get('batched_budget',4096))
    steps=[]
    streams=defaultdict(set)
    counts=defaultdict(int)
    last=defaultdict(int)
    queue=defaultdict(list)
    for side,b,t,batch,sampled in sorted(x['steps'],key=lambda s:s[2]):
        if not any(i in req for i in batch):continue
        assert all(i in req for i in batch)
        graph,padded=desc.get((side,t),('unknown',None))
        work=sum(batch.values())
        if padded is not None:assert work<=padded
        old=streams[side]
        before=len(old)
        now=set(sampled)
        active=now & old
        fresh=now-old
        pending=set(batch)-old
        prefix=sum(batch[i] for i in pending if i not in now or batch[i]>1)
        for i in fresh:
            assert req[i]['first']==t
        for i in batch:
            if i not in old:
                counts[i]+=batch[i]
                if i in now:assert counts[i]==req[i]['d']
                queue[i].append((b,t,batch[i]))
            else:assert batch[i]==1
        if phase in ('separate','pipeline'):
            assert old.issubset(now)
            # The last prompt token uses a decode-sized step. The public API
            # has not seen a single output at the end of the prefill steps.
            assert not (prefix and (old or sampled))
            assert all(batch[i]==1 and len(queue[i])>=1 for i in fresh)
        stages=('mixed' if before else 'input') if prefix else ('launch' if fresh else 'generating')
        steps.append(dict(side=side,kind=stages,t=t,work=work,ms=(t-b)/1e6,
            ready=before,prefix=prefix,new=len(fresh),outputs=len(now),graph=graph,padded=padded,
            missed=len(old-now),gap200=sum(t-last[i]>200000000 for i in active)))
        old.update(fresh)
        for i in now:
            last[i]=t
            if t==req[i]['last']:old.remove(i)
    assert all(not group for group in streams.values())
    assert sum(v['outputs'] for v in steps)==sum(r['y'] for r in req.values())
    per=[]
    for i,r in req.items():
        v=vs[i]
        q=queue[i]
        assert q and r['first']==q[-1][1]
        start=v['start']; eligible=v.get('d_eligible',v['d_submit']); submit=v['d_submit']
        first=v['tokens'][0]
        reserved=v.get('reserved',submit)
        chosen=v.get('chosen',reserved)
        times=[start,eligible,reserved,chosen,submit,q[0][0],q[-1][1],first,v['end']]
        assert times==sorted(times)
        parts=[(y-x0)/1e6 for x0,y in zip(times,times[1:])]
        keys=['to_eligible','reservation','to_binding','after_binding','to_worker','worker_to_first','to_client','stream']
        rec={k+'_ms':cost for k,cost in zip(keys,parts,strict=True)}
        assert abs(sum(parts)-r['latency_ms'])<.001
        wait=(q[-1][0]-q[-2][1])/1e6 if len(q)>1 and q[-1][2]==1 else 0.
        per.append(dict(arm=a,id=i,side=r['decode'],lane=r['lane'],turn=r['k'],
            first_ns=r['first'],ttft_ms=r['ttft_ms'],latency_ms=r['latency_ms'],
            final_token_wait_ms=wait,**rec))
    prof=[]
    for kind,g in sorted({(e['kind'],e['graph']) for e in steps}):
        group=[e for e in steps if (e['kind'],e['graph'])==(kind,g)]
        dur=[e['ms'] for e in group]
        prof.append(dict(**head,kind=kind,graph=g,steps=len(group),
                     total_worker_s=sum(dur)/1000,median_ms=median(dur),mean_ms=mean(dur),p95_ms=quant(dur,.95),
                     positions=sum(e['work'] for e in group),
                     padded=sum(e['padded'] for e in group) if g!='unknown' else None,
                     first=sum(e['new'] for e in group),output=sum(e['outputs'] for e in group),
                     missed=sum(e['missed']for e in group),gap200=sum(e['gap200']for e in group)))
    starts=[v['new']for v in steps if v['new']]
    generating=[v['outputs']for v in steps if v['outputs']]
    out=dict(**head,n=len(req),total_steps=len(steps),steps_sampling=len(generating),
        sampling_batch=mean(generating),n_starts=len(starts),start_batch=mean(starts),
        p50_start_batch=median(starts),max_start=max(starts),
        big_input=sum(e['prefix']>0 for e in steps),
        with_live_streams=sum(e['prefix']>0 and e['ready']>0 for e in steps),
        exposed=sum(e['ready'] for e in steps if e['prefix']>0),
        one_page_mixed=sum(e['ready']>0 and e['prefix']==2048 for e in steps),
        one_page_padded3072=sum(e['ready']>0 and e['prefix']==2048 and e['padded']==3072
                                for e in steps) if desc else None,
        device_gap200=sum(e['gap200']for e in steps),
        ttft_p95_ms=quant([p['ttft_ms']for p in per],.95),
        latency_p95_ms=quant([p['latency_ms']for p in per],.95))
    out.update({k:mean([r[k] for r in per]) for k in per[0] if k.endswith('_ms')})
    return out, prof, per


def main():
    info=[];profiles=[];detail=[]
    for b in batches():
        todo=[a for a in read(b/'D.json')['arms'] if read(b/a/'config.json').get('design')in ('warm','cold')]
        if not todo:continue
        desc={(e['instance'],e['step_ns']):(e['graph'],e['padded'])
              for e in records(b/'events-D.jsonl.gz') if e['event']=='sample_step'and 'graph' in e}
        for a,x in load(b).items():
            if a not in todo:continue
            if 'overlay' in x['cfg']:
                assert desc and all((side,t)in desc for side,_,t,_,_ in x['steps'])
            out,prof,per=timing(b,x,a,desc)
            info.append(out);profiles.extend(prof);detail.extend(per)
    write(ROOT/'study/timing.csv',info)
    write(ROOT/'study/graph.csv',profiles)
    write(ROOT/'study/to-first.csv',detail)
    print(len(info),'service windows,',len(detail),'requests through the client')


if __name__=='__main__':main()
