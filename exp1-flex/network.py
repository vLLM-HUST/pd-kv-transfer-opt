"""One shared monotonic clock. Never sum overlapping link busy intervals."""
from verify import span, BYTES
from statistics import mean

def qtile(a,frac):
    s=sorted(a)
    if not s:return None
    k=(len(s)-1)*frac
    i=int(k)
    return s[i]+(k-i)*(s[min(i+1,len(s)-1)]-s[i])

def avg(a):
    return mean(a) if a else None

def peak(items):
    # Outstanding payloads *before* service only, excluding both in service.
    q=n=longest=0
    first=None
    for t,delta in sorted([(a,z) for a,_,z in items]+[(b,-z) for _,b,z in items]):
        q+=delta
        if q and first is None:first=t
        if not q and first is not None:
            longest=max(longest,t-first)
            first=None
        assert q>=0
        n=max(n,q)
    assert q==0
    return n,longest/1e9

def network(meta,idx,summary):
    arm=meta['arm']
    origin=meta['origin']
    final=origin+round(summary['seconds']*1e9)
    flows=[]
    busy=[]
    items=[]
    enqueue=[]
    for rid,e in idx.items():
        if not e.get('send'):continue
        a,s,r,h=[e[k][0] for k in ('stage','send','recv','load')]
        assert a['ns']<=r['queued']<s['begin']<s['ns'] and h['begin']>=r['end']
        b=s['begin']
        z=s['size']
        busy.append((b,s['ns']))
        items.append((r['queued'],b,z))
        enqueue.append((a['ns'],b,z))
        dto=e['dto'][0]['ns'] if e.get('dto') else None
        pc=e['pdone'][0]['ns'] if e.get('pdone') else None
        flows.append(dict(arm=arm,id=rid,src=s['inst'],dest=h['inst'],size=z,
            begin_token=a['wire_start'],end_token=a['wire_end'],submit_s=(r['queued']-origin)/1e9,
            start_s=(b-origin)/1e9,end_s=(s['ns']-origin)/1e9,queue_s=(b-r['queued'])/1e9,
            rx_header_s=(r['begin']-r['queued'])/1e9,tx_s=(s['ns']-b)/1e9,rx_s=(r['end']-r['begin'])/1e9,
            pack_s=(a['ns']-a['begin'])/1e9,load_s=(h['ns']-h['begin'])/1e9,
            rpc_s=(dto-pc)/1e9 if dto else None,ready_s=(h['ns']-pc)/1e9 if pc else None,
            handoff_s=(h['ns']-a['begin'])/1e9,clock_wait_s=s['waits']/1e9))
    limit=origin+meta['plan'][-1]['arrival']
    def cut(iv,a,b):
        return span((max(x,a),min(y,b)) for x,y in iv if x<b and y>a)
    active=span(busy)
    queued=[(x,y) for x,y,z in items]
    significant=[(x+10_000_000,y) for x,y in queued if y-x>10_000_000]
    peak_b,consecutive=peak(items)
    maximum,stable=peak([(x+10_000_000,y,z) for x,y,z in items if y-x>10_000_000])
    assert sum(x['size'] for x in flows)==summary['kv']
    # Rate in decimal Gbit/s. active divided by link rate expressed as utilization.
    res=dict(arm=arm,flows=len(flows),bytes=summary['kv'],tokens=summary['kv']//BYTES,
             active_s=active/1e9,window_gbps=summary['kv']*8/(final-origin),
             utilization_pct=summary['kv']*8/(final-origin)*100,
             active_gbps=summary['gbps'] if active else None,
             active_during_arrivals_pct=100*cut(busy,origin,limit)/(limit-origin),
             queue_nonempty_s=span(queued)/1e9,queue_over10ms_s=span(significant)/1e9,
             queue_peak_bytes=peak_b,stage_ready_peak_bytes=peak(enqueue)[0],
             longest_queue_s=consecutive,longest_over10ms_s=stable,peak_over10ms_bytes=maximum,
             last_queue_bytes=sum(z for a,b,z in items if a<=limit<b),
             last_transfer_s=(max(y for x,y in busy)-origin)/1e9 if busy else None)
    for field in ['pack_s','queue_s','rx_header_s','tx_s','rx_s','load_s','rpc_s','ready_s','handoff_s','clock_wait_s']:
        v=[f[field] for f in flows if f[field] is not None]
        res[field]=avg(v)
        res[field+'_p95']=qtile(v,.95)
    # Integrate exact busy time, sample backlog, never estimate 1s bytes by prorating flows.
    windows=[]
    for a in range(origin,final,1_000_000_000):
        b=min(a+10**9,final)
        windows.append(dict(arm=arm,t=(a-origin)//10**9,window_s=(b-a)/1e9,
            active_pct=100*cut(busy,a,b)/(b-a),queue_over10ms_pct=100*cut(significant,a,b)/(b-a),
            at_start_bytes=sum(z for x,y,z in items if x<=a<y)))
    return res,flows,windows
