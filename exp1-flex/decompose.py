"""Where did the finite replay end? Follow the last sessions and match batch sizes."""
from statistics import mean
from network import avg, qtile

def sessions(meta,requests):
    out=[]
    for i,p in enumerate(meta['plan']):
        q=sorted((x for x in requests if x['session']==i),key=lambda x:x['turn'])
        r=q[-1]
        release=p['arrival']/1e9
        duration=r['end_s']-release
        ttft=sum(x['ttft_s'] for x in q)
        decode=sum((x['tpot_ms'] or 0)*(x['out']-1)/1000 for x in q)
        out.append(dict(arm=meta['arm'],session=i,dest=r['dest'],cohort=r['cohort'],
            arrival_s=release,out=sum(x['out'] for x in q),turns=len(q),
            input1=q[0]['added'],finish_s=r['end_s'],duration_s=duration,ttft_sum_s=ttft,
            decode_sum_s=decode,rest_s=duration-ttft-decode))
    out.sort(key=lambda x:x['finish_s'],reverse=True)
    for rank,x in enumerate(out,1):
        x['last_rank']=rank
    return out

def overlap(meta,events,requests,batches):
    # Distinguish co-scheduled forwards, and whether a mixed step also incurs P-side export.
    arm=meta['arm']
    paths={r['id']:r['path'] for r in requests}
    reference={(r['inst'],r['decode_batch']):r['pure_ms'] for r in batches if r['pure_steps']}
    out=[]
    for side in ('P','D'):
        steps=[e for e in events if e['event']=='batch' and e['inst'].startswith(side)
               and e['dec'] and e['pf']]
        if not steps:continue
        for kind in ('all','with_PD','local_only'):
            selected=[e for e in steps if kind=='all' or
                      ('with_PD' if any(paths.get(i,'PD')=='PD' for i in e['pf']) else 'local_only')==kind]
            if not selected:continue
            matched=[(e,reference[e['inst'],len(e['dec'])]) for e in selected
                       if (e['inst'],len(e['dec'])) in reference]
            out.append(dict(arm=arm,side=side,kind=kind,mixed_steps=len(selected),
                mixed_tokens=sum(len(e['dec']) for e in selected),
                pf_tokens=sum(e['nt'] for e in selected),pf_peak=max(e['nt'] for e in selected),
                matched=len(matched),matched_mix_ms=avg([e['ms'] for e,_ in matched]),
                matched_pure_ms=avg([p for _,p in matched]),mix_ms_p95=qtile([e['ms'] for e in selected],.95)))
    return out
