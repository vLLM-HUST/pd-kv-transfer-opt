"""Rebuild service intervals without using any queue or timeseries summary as input.
Only successful in-window submissions whose complete state transitions were observed are linked.
The first D runner timestamp is not taken to denote the time that a request became eligible.
"""
from audit import *

def extract(root,series,arm,joined,plan):
    folder=root/arm
    client=list(rows(folder/'client.jsonl.gz'))
    start,=[e['window_start'] for e in client if 'window_start' in e]
    req={x['id']:x for x in client if x.get('start',0)>=start and x.get('state')=='done'}
    lookup={v[k]:i for i,v in req.items() for k in ('p_id','d_id')}
    def rid(k):return lookup.get(de_rid(k))
    def t(ns):return (ns-start)/NS
    g=defaultdict(lambda:defaultdict(dict));steps=defaultdict(list)
    pfirst={};ps=[];layouts={};stream=defaultdict(list);sources={}
    for f in sorted(folder.glob('events-*.gz')):
        for e in rows(f):
            role=e['instance'];kind=e['event']
            if kind=='layout':layouts[role]=e['blocks']-1
            if role=='P0':
                if kind=='sent' and e.get('request') and (i:=rid(e['request'])):
                    sources[(i,e['rank'])]=e
                if kind=='schedule':
                    for raw,n in e['scheduled'].items():
                        i=rid(raw)
                        if i in req:pfirst[i]=min(pfirst.get(i,1000),t(e['ts_ns']))
                if kind=='sample_step' and t(e['begin'])>=0:
                    ps.append(dict(series=series,arm=arm,begin=t(e['begin']),duration=(e['step_ns']-e['begin'])/NS,
                          batch=len(e['batch']),tokens=sum(e['batch'].values())))
                continue
            if kind=='sample_step':
                stream[role].append(e['step_ns'])
                for i in e['requests']:
                    if i in req:steps[i].append((e['begin'],e['step_ns']))
            if kind in ('queued','restored','received'):
                i=rid(e['request'])
                if i in req:
                    assert req[i]['decode']==role
                    assert e['rank'] not in g[i][kind]
                    g[i][kind][e['rank']]=e
    assert set(pfirst)==set(g)==set(steps)==set(req)
    if series=='diag':assert layouts=={'P0':172,'D0':172,'D1':172},layouts
    ranks=[];jobs=[]
    stream={k:np.array(sorted(v),dtype=np.int64) for k,v in stream.items()}
    for i,r in req.items():
        gg=g[i];n=r['input_tokens']-1
        m=plan.loc[i];proj=joined.loc[i]
        assert n==m.W and proj.decode==r['decode']
        early=min(u['ts_ns'] for u in gg['queued'].values())
        last=max(u['ts_ns'] for u in gg['received'].values())
        first_start=min(u[0] for u in steps[i]);stop=max(u[1] for u in steps[i])
        assert early<last<=first_start<=stop
        assert abs(proj.kv_s-(last-early)/NS)<1e-5
        assert (last-early)>0 and len(steps[i])==r['target_tokens']
        base=dict(series=series,arm=arm,home=proj.decode,id=i)
        cr=max(range(2),key=lambda j:gg['received'][j]['ts_ns'])
        for j in range(2):
            q,b,a=(gg[k][j] for k in ('queued','restored','received'))
            assert b['hits']==proj['d_hits_r'+str(j)]
            total=a['attention']+a['recurrent']+a['conv']
            times=[q['ts_ns'],b['get_start'],b['ts_ns'],a['start'],a['first'],a['received'],a['ts_ns']]
            assert times==sorted(times),times
            stage={k:(v-u)/NS for k,u,v in zip(['wait','restore','launch','first','tcp','finish'],times,times[1:])}
            early_wait=(times[0]-early)/NS
            if cr==j:assert abs(early_wait+sum(stage.values())-proj.kv_s)<1e-5
            src={};peer='D0' if proj.decode=='D1' else 'D1'
            if sources:
                pe=sources[(i,j)]
                src=dict(d2h_start=t(pe['d2h_start']),d2h_end=t(pe['d2h_end']),d2h=(pe['d2h_end']-pe['d2h_start'])/NS,
                         sent=t(pe['ts_ns']),wire_begin=t(pe['send_start']))
            for role,key in [(proj.decode,'near'),(peer,'peer')]:
                pts=stream[role]
                for ms in (25,50,100,200,500):
                    hi=np.searchsorted(pts,a['received'],side='left')
                    lo=np.searchsorted(pts,a['received']-ms*10**6,side='left')
                    src[f'{key}_{ms}']=int(hi-lo)
                src[key+'_since']=(a['received']-pts[hi-1])/NS if hi else np.nan
            ranks.append(dict(**base,rank=j,critical=j==cr,hits=b['hits'],pages=b['missing'][0],wire_B=total,**src,
                         enqueue=t(q['ts_ns']),get=t(b['get_start']),destination=t(b['ts_ns']),request=t(a['start']),
                         header=t(a['first']),land=t(a['received']),ready=t(a['ts_ns']),
                         early_wait=early_wait,service=(times[-1]-times[1])/NS,**stage))
        jobs.append(dict(**base,W=n,planned=m.base,exact=m.exact,output=proj.output,wire_B=proj.wire_B,
                start=t(r['start']),p_first=pfirst[i],p_end=t(r['p_end']),enqueue=t(early),
                ready=t(last),first_step=t(first_start),end=t(stop),client_end=t(r['end']),
                blocks=sum(gg['queued'][0]['logical_missing']),switch=bool(m.best_age>1),
                first=m.turn==m['first'],session=m.session))
    return jobs,ranks,ps

def main():
    base,out=map(Path,sys.argv[1:3])
    joined=pd.read_csv(out/'joined.csv')
    plan=pd.read_csv(out/'plan.csv').set_index('id')
    jobs=[];ranks=[];ps=[]
    for s,root in [('pilot',base),('diag',base/'diagnosis')]:
        for a in 'AB':
            g=joined[(joined.series==s)&(joined.arm==a)].set_index('id')
            j,r,p=extract(root,s,a,g,plan);jobs.extend(j);ranks.extend(r);ps.extend(p)
            print(s,a,len(j),len(r),len(p),flush=True)
    assert len(jobs)==len(joined)
    for arr,file in [(jobs,'job_events'),(ranks,'rank_events'),(ps,'p_steps')]:
        pd.DataFrame(arr).to_csv(out/(file+'.csv'),index=False,float_format='%.9f',lineterminator='\n')

if __name__=='__main__':main()