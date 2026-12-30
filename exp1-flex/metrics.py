"""Stage, client and worker metrics, independent of the device runtime."""
from collections import Counter
from statistics import mean
from verify import instances,span,BYTES
from network import avg,qtile

def percentiles(x,y):
    s=[r[y] for r in x if r[y] is not None]
    return {y:avg(s),**{y+'_'+str(q):qtile(s,q/100) for q in (50,95,99)}}

def timing(x):
    return dict(requests=len(x),completed=len(x),failed=0,out=sum(r['out'] for r in x),
                tpot_n=sum(r['tpot_ms'] is not None for r in x),
                within30_pct=100*mean(r['e2e_s']<=30 for r in x),
                **percentiles(x,'ttft_s'),**percentiles(x,'tpot_ms'),**percentiles(x,'e2e_s'))

def requests(meta,rows,ix,times,ev):
    org=meta['origin']
    out=[]
    place=[]
    last={}
    owner={}
    mixed=Counter()
    done=Counter()
    scheduled={}
    for e in ev:
        if e['event']!='batch': continue
        for rid in (*e['pf'],*e['dec']):
            scheduled.setdefault((rid,e['inst']),e['schedule'])
        if e['pf']:mixed.update(e['dec'])
        done.update(e['dec'])
    for r in sorted(rows,key=lambda x:x['begin']):
        rid=r['id']
        e=ix[rid]
        i,k,y,h=r['session'],r['turn'],r['out'],r['hist']
        route=e['route'][0]
        dest=route['dest']
        assert dest==owner.setdefault(i,dest)
        wire=not route['local']
        assert e['dfirst'][0]['ns']<=r['first']
        ts=times[rid]
        tpot=(ts[-1]-ts[0])/(y-1)/1e6 if y>1 else None
        ready=r['planned'] if k==1 else last[i]['end']
        x=dict(arm=meta['arm'],id=rid,session=i,turn=k,phase='first' if k==1 else 'follow',
               cohort='long' if route['long'] else 'other',path=route['path'],dest=dest,
               start_s=(r['begin']-org)/1e9,end_s=(r['end']-org)/1e9,lag_ms=(r['begin']-ready)/1e6,
               ttft_s=(r['first']-r['begin'])/1e9,tpot_ms=tpot,e2e_s=(r['end']-r['begin'])/1e9,
               max_gap_ms=max((b-a for a,b in zip(ts,ts[1:])),default=0)/1e6,
               hist=h,added=r['add'],n=r['n'],out=y,mixed_steps=mixed[rid],
               p_before_rpc_s=(e['pdone'][0]['ns']-r['begin'])/1e9 if wire else None,
               d_submit_s=(e['dto'][0]['ns']-r['begin'])/1e9,
               submit_to_first_s=(ts[0]-e['dto'][0]['ns'])/1e9,
               ctrl_us=(route['decided']-route['decision'])/1e3,
               wire_bytes=sum(t['size'] for t in e['send']+ix.get(rid+'-fill',{}).get('send',[])))
        out.append(x)
        assert done[rid]==y-1
        for key in (rid,rid+'-fill'):
            if key not in ix:continue
            z=ix[key]
            for f in z['finish']:
                inst=f['inst']
                steps=[s for s in z['step'] if s['inst']==inst]
                s=steps[0]
                n=s['n']
                producer=wire and inst!=dest
                hit,ext=s['apc'],s['ext']
                compute=sum(v['take'] for v in steps)
                hist=min(n,h)
                assert compute+hit+ext==n
                valid=max(0,hist-1)//128*128
                # APC on a strict P cannot contain the previous turn's D-only answer.
                available=(min(hist,last[i]['n'])//128*128 if producer and k>1 else valid)
                available=min(available,valid)
                if key==rid:assert hit<=available,(rid,s,available)
                sent=sum(u['size'] for u in z['send'] if u['inst']==inst)
                received=sum(u['size'] for u in z['recv'] if u['inst']==inst)
                pf_history=max(0,hist-hit-ext)
                place.append(dict(arm=meta['arm'],id=key,inst=inst,role='source' if producer else 'generate',
                    input=n,hist=hist,apc=hit,apc_potential=available,lost_apc_tokens=max(0,available-hit),
                    ext=ext,pf=compute,history_pf=pf_history,
                    unseen_output_pf=max(0,hist-last[i]['n']) if producer and k>1 else 0,
                    dec=f['outputs']-1,out=0 if producer else f['outputs'],sent=sent,received=received,
                    start=scheduled[key,inst],finish=f['ns']))
        last[i]=r
    return out,place

def system(meta,q,summary):
    arm=meta['arm']
    groups=[]
    for phase in ('all','first','follow'):
        for c in ('all','long','other'):
            sel=[r for r in q if phase in ('all',r['phase']) and c in ('all',r['cohort'])]
            if not sel:continue
            groups.append(dict(arm=arm,phase=phase,cohort=c,**timing(sel)))
    end=max(q,key=lambda x:x['end_s'])
    s100=sorted(max(r['end_s'] for r in q if r['session']==i) for i in range(100))
    first=[x for x in q if x['turn']==1]
    follow=[x for x in q if x['turn']>1]
    total=dict(arm=arm,throughput=summary['throughput'],seconds=summary['seconds'],**timing(q),
               session50_s=s100[49],session90_s=s100[89],session95_s=s100[94],session99_s=s100[98],
               last_session=end['session'],last_dest=end['dest'],last_cohort=end['cohort'],
               final_arrival_s=meta['plan'][-1]['arrival']/1e9,launch_lag_max_ms=max(x['lag_ms'] for x in first),
               follow_gap_max_ms=max(x['lag_ms'] for x in follow),decision_us=avg([x['ctrl_us'] for x in q]))
    first_window=summary['seconds']-meta['plan'][0]['arrival']/1e9
    total.update(first_release_seconds=first_window,first_release_throughput=total['out']/first_window)
    return total,groups

def devices(meta,events,place,seconds):
    arm=meta['arm']
    inst=[]
    detail=[]
    for unit in instances:
        pos=[e for e in place if e['inst']==unit]
        ev=[e for e in events if e['inst']==unit]
        b=sorted([e for e in ev if e['event']=='batch'],key=lambda e:e['begin'])
        dec=[e for e in b if e['dec']]
        mixed=[e for e in dec if e['pf']]
        pure=[e for e in dec if not e['pf']]
        pre=[e for e in b if not e['dec']]
        def millis(group):return sum(e['ms'] for e in group)
        busy=millis(b)/1e3
        assert busy<=seconds+.01
        totals={k:sum(x[k] for x in pos) for k in ('pf','dec','out','apc','apc_potential','lost_apc_tokens','ext','history_pf','unseen_output_pf','sent','received')}
        assert totals['pf']==sum(e['nt'] for e in b)
        assert totals['dec']==sum(len(e['dec']) for e in dec)
        output_overlap=sum(len(e['dec']) for e in mixed)
        worker_intervals=span((x['start'],x['finish']) for x in pos)/1e9
        inst.append(dict(arm=arm,inst=unit,**totals,forward_s=busy,outside_forward_s=seconds-busy,
                  forward_pct=100*busy/seconds,scheduled_s=worker_intervals,unscheduled_s=seconds-worker_intervals,
                  pack_load_s=sum(e['ns']-e['begin'] for e in ev if e['event'] in ('stage','load'))/1e9,
                  steps=len(b),batch_mean=avg([len(e['dec']) for e in dec]),
                  batch_peak=max((len(e['dec']) for e in dec),default=0),
                  batch_weighted=sum(len(e['dec'])*e['ms'] for e in dec)/millis(dec) if dec else None,
                  pure_pf_steps=len(pre),pure_pf_s=millis(pre)/1000,decode_steps=len(dec),
                  pure_dec_s=millis(pure)/1000,mixed_steps=len(mixed),mixed_s=millis(mixed)/1000,
                  mixed_dec_tokens=output_overlap,mixed_pct=100*len(mixed)/len(dec) if dec else None,
                  mixed_ms=avg([e['ms'] for e in mixed]),pure_dec_ms=avg([e['ms'] for e in pure])))
        # Match mixed and decode-only forward elapsed times by actual decode batch, within unit.
        for count in sorted(set(len(e['dec']) for e in dec)):
            u=[e for e in mixed if len(e['dec'])==count]
            v=[e for e in pure if len(e['dec'])==count]
            detail.append(dict(arm=arm,inst=unit,decode_batch=count,pure_steps=len(v),mixed_steps=len(u),
                   pure_ms=avg([e['ms'] for e in v]),mixed_ms=avg([e['ms'] for e in u]),
                   mix_prefill=avg([e['nt'] for e in u]),mix_peak=max((e['nt'] for e in u),default=0)))
    assert sum(e['out'] for e in inst)==124713
    assert sum(e['sent'] for e in inst)==sum(e['received'] for e in inst)==sum(e['ext'] for e in inst)*BYTES
    return inst,detail
