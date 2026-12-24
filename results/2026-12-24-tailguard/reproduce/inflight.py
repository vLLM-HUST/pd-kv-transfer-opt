"""Follow each real D-side stream through other requests' admission and restore events.
Input is the public/archived client-and-worker timing export only. D0,D1 and client
use the same host clock. No timestamps from P are used. All local *_ns are relative
to the beginning of the formal window. No prompt text or tokens are saved.
"""
from collections import Counter,defaultdict
from pathlib import Path
import gzip,sys,io
import numpy as np,pandas as pd
from audit import de_rid,events,rows,write,ATT

def extract(src,series,arm):
    path=(src if series=='pilot' else src/'diagnosis')/arm
    c=list(rows(path/'client.jsonl.gz'))
    t0,=[r['window_start'] for r in c if 'window_start' in r]
    req={r['id']:r for r in c if 'start' in r and r['start']>=t0}
    assert len(req)==sum('start' in r and r['start']>=t0 for r in c)
    by={r['d_id']:k for k,r in req.items() if 'd_id' in r}
    good={k:v for k,v in req.items() if v['state']=='done'}
    assert set(by.values())==set(good) and len(good)>0
    steps=defaultdict(list);stages=defaultdict(dict)
    for e in events(path):
        if e['instance']=='P0' or e['ts_ns']<t0:continue
        role,kind=e['instance'],e['event']
        if kind=='sample_step':
            assert e['begin']<=e['step_ns']<=e['ts_ns']
            assert set(e['batch'].values())=={1}
            assert set(by[de_rid(k)] for k in e['batch'])==set(e['requests'])
            assert len(e['batch'])==len(e['requests'])
            steps[role].append(e)
        if kind in ('queued','restored','received'):
            key=by[de_rid(e['request'])]
            assert req[key]['decode']==role
            rank=e['rank']
            assert kind not in stages[key,rank]
            stages[key,rank][kind]=e
    assert set(steps)=={'D0','D1'}
    jobs=[];tokens=[];logs=[]
    for role,seq in sorted(steps.items()):
        seq.sort(key=lambda e:e['step_ns'])
        acc=Counter();prev=set();prior_time=0
        for i,e in enumerate(seq):
            assert e['step_ns']>prior_time
            prior_time=e['step_ns']
            active=set(e['requests']);new=active-prev
            assert len(new)<=1
            for k in sorted(active):
                assert good[k]['decode']==role
                j=acc[k];acc[k]+=1
                assert (j==0)==(k in new) # uninterrupted observed service after first item
                client=good[k]['tokens'][j]
                assert client>=e['step_ns']
                tokens.append((series,arm,role,k,i,j+1,len(active),int(bool(new)),
                        e['begin']-t0,e['step_ns']-t0,client-t0))
            prev=active
        for k in sorted(acc):
            r=good[k];assert acc[k]==r['target_tokens']==len(r['tokens'])
            row=dict(series=series,arm=arm,decode=role,id=k,prompt=r['input_tokens'],out=acc[k],
                     submit_ns=r['start']-t0,post_ns=r['d_submit']-t0,finish_ns=r['end']-t0)
            for rank in [0,1]:
                g=stages[k,rank]
                q,h,v=g['queued'],g['restored'],g['received']
                assert q['hbm_tokens']==0 and h['missing'][0]*ATT==v['attention']
                rr=dict(queued=h['queued'],get=h['get_start'],restored=h['ts_ns'],pull=v['start'],
                        first=v['first'],received=v['received'],ready=v['ts_ns'])
                assert sorted(rr.values())==list(rr.values())
                assert r['d_submit']<=rr['queued']<=q['ts_ns']<=rr['get']<=rr['ready']<=r['tokens'][0]
                logs.append(dict(series=series,arm=arm,decode=role,id=k,rank=rank,hits=h['hits'],
                    wire_B=v['attention']+v['recurrent']+v['conv'],**{t+'_ns':nw-t0 for t,nw in rr.items()}))
            jobs.append(row)
    T=pd.DataFrame(tokens,columns='series arm decode id step item size entry begin_ns sample_ns client_ns'.split())
    L=pd.DataFrame(logs)
    R=pd.DataFrame(jobs)
    assert len(R)==len(good) and len(L)==2*len(good)
    avg=L.groupby('id').agg(hits0=('hits','min'),hits1=('hits','max'),wire_B=('wire_B','sum'),
                 queued_ns=('queued_ns','min'),get_ns=('get_ns','min'),restored_ns=('restored_ns','max'),
                 first_ns=('first_ns','min'),received_ns=('received_ns','min'),ready_ns=('ready_ns','max'))
    R=R.join(avg,on='id',validate='1:1')
    W=T.groupby('id').agg(first_item_ns=('sample_ns','min'),last_item_ns=('sample_ns','max'),
           client_first_ns=('client_ns','min'),client_last_ns=('client_ns','max'),first_step=('step','min'),
           last_step=('step','max'))
    R=R.join(W,on='id',validate='1:1')
    assert (R.last_step-R.first_step+1==R.out).all()
    assert (R.ready_ns<=R.first_item_ns).all()
    return R,L,T

def main(src,out):
    tables=[extract(src,s,a) for s in ['pilot','diag'] for a in ['A','B']]
    j,r,t=[pd.concat(c,ignore_index=True) for c in zip(*tables)]
    w=pd.read_csv(out/'joined.csv')
    ref=j.merge(w,on=['series','arm','decode','id'],validate='1:1',suffixes=('','_orig'))
    assert len(ref)==816
    assert (ref.prompt==ref.prompt_orig).all() and (ref.wire_B==ref.wire_B_orig).all()
    assert np.allclose(ref.ready_ns-ref.queued_ns,ref.kv_s*1e9,rtol=1e-5,atol=3e5)
    assert (ref.out==ref.output).all() and np.allclose(ref.start_s*1e9,ref.submit_ns,rtol=1e-7,atol=1e3)
    write(j,out,'inflight_jobs')
    write(r,out,'inflight_ranks')
    # Compress deidentified timing rows only. Force constant gzip header for independent verification.
    with (out/'inflight_items.csv.gz').open('wb') as raw:
        with gzip.GzipFile(filename='',fileobj=raw,mode='wb',compresslevel=6,mtime=0) as g:
            g.write(t.to_csv(index=False,lineterminator='\n').encode('utf8'))
    print(j.groupby(['series','arm']).agg(n=('id','size'),output=('out','sum'),last=('finish_ns','max')))
    print('items',len(t),'stages',len(r),'runs',len(tables))
if __name__=='__main__':main(*map(Path,sys.argv[1:3]))
