"""Verify the published experiment with only Python 3.10+ and the repository."""
from collections import Counter
import csv
import gzip
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean
import tempfile

from assemble import build
from boundary import configure
from quality import overlap, natural, boundary_counts
from evidence import audit, read, index, BYTES
from fit import fit, error
from replay import replay, predict, interpolate

HERE=Path(__file__).resolve().parent
REPORT=HERE.parent/'results/2026-12-31-ride-ampd'
RAW=REPORT/'raw'
OLD=REPORT.parent/'2026-12-28-ride-ppd/raw/out/stable1r000'
OUT=RAW/'out'


def load(p):
    return json.loads(p.read_bytes())


def sha(p):
    return sha256(p.read_bytes()).hexdigest()


def write(name,rows):
    assert rows
    with (REPORT/(name+'.csv')).open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        for row in rows:
            w.writerow({k:round(v,6) if isinstance(v,float) else v for k,v in row.items()})


def same_plan(rows,meta):
    prior=load(OLD/'case.json')
    with gzip.open(OLD/'requests.jsonl.gz') as f:
        ref={(x['session'],x['turn']):x for x in map(json.loads,f)}
    assert len(rows)==len(ref)==452
    for x in rows:
        old=ref.pop((x['session'],x['turn']))
        for k in ('added','n','hist','add','target','seed'):
            assert x[k]==old[k],(x['id'],k)
        if x['turn']==1:
            assert x['planned']-meta['origin']==old['planned']-prior['origin']
        else:
            assert x['planned'] is None and old['planned'] is None
    assert not ref and sum(r['out']for r in rows)==124713


def pooled(ev):
    # Union of all payload send intervals, including pacing and contention.
    ends=0
    elapsed=0
    size=0
    for x in sorted((e for e in ev if e['event']=='send'),key=lambda e:e['begin']):
        assert x['due']-x['first']>=8*x['size']
        elapsed+=max(0,x['ns']-max(ends,x['begin']))
        ends=max(ends,x['ns'])
        size+=x['size']
    assert size*8<=elapsed
    return 8*size/max(1,elapsed)


def measure(rows,ev,meta,model):
    idx=index(ev)
    batches={(rid,b['inst']):b for b in ev if b['event']=='batch' for rid in b['pf']}
    ledger=[]
    for r in sorted(rows,key=lambda x:x['begin']):
        rid=r['id']
        e=idx[rid]
        route,=e['route']
        j,d=route['worker'],route['dest']
        steps={s['inst']:s for s in e['step']}
        pwork=steps[j]['take'] if j!=d else 0
        dwork=steps[d]['take']
        assert pwork+dwork==r['add']+int(r['hist']>0)
        cost=route['costs']
        def tx(side):
            return sum(x['size']for x in e['send'] if x['src'][0]==side)
        stamp=e['pop'][0]['at']
        b=batches[rid,j]
        stats=route['stats']
        ledger.append(dict(id=rid,turn=r['turn'],worker=j,owner=d,rule=route['rule'],
            hist=r['hist'],added=r['add'],output=r['out'],apc=steps[d]['apc'],
            tail=max(0,r['hist']-1)%128,p_work=pwork,d_first_step=dwork,
            D_to_P=tx('D'),P_to_D=tx('P'),p0_ms=stats['P0'][1],p1_ms=stats['P1'][1],
            itl_ms=stats[d][1],p0_n=stats['P0'][0],p1_n=stats['P1'][0],itl_n=stats[d][0],
            selected_n=stats[j][0],pending=len(route['pending'][j]),
            receipt_to_pop_ms=(stamp-route['received'])/1e6,
            receipt_to_submit_ms=(e['submit'][0]['ns']-route['received'])/1e6,
            d_cost=cost.get(d,{}).get('total',''),
            p0_cost=cost.get('P0',{}).get('total',''),p1_cost=cost.get('P1',{}).get('total',''),
            waiting_ms=(stamp-route['enq'])/1e6,scheduled_ns=b['schedule'],
            pred_ms=predict(model,route,j),actual_ms=b['ms'],ttft_ms=(r['first']-r['begin'])/1e6,
            e2e_ms=(r['end']-r['begin'])/1e6))
    return ledger


def describe(d,model,cfg,attestation):
    result=audit(d)
    rows,ev,m=read(d)
    start,=[e for e in ev if e['event']=='begin']
    assert start['origin']==m['origin'] and start['mode']==m['mode']
    expected,carry=attestation[start['config']]
    assert expected==m['status']['model']
    assert carry==(m['arm']=='carry01')
    first=[r for r in rows if r['turn']==1]
    live=m['mode']=='ampd'
    if m['op']=='ampd':same_plan(rows,m)
    moves=[]
    details=[]
    if model:
        moves=replay(ev,cfg,model,force=not live,carry=carry)
        details=measure(rows,ev,m,model)
    rules=Counter(e['rule']for e in ev if e['event']=='route')
    elapsed=(max(x['end']for x in rows)-min(x['planned'] or x['begin'] for x in first))/1e9
    gap=sum(x['last']-x['first']for x in rows)
    delta=result['output']-len(rows)
    category='pilot'
    if m['arm'] in ('prof06','order04','pressure03','probe04','exact04','overlap02','concurrent01'):
        category='mechanism'
    if live:category='sensitivity' if carry else 'primary'
    return dict(**result,category=category,op=m['op'],sessions=len(first),elapsed_s=elapsed,
                output_per_s=result['output']/elapsed,ttft_ms=mean((x['first']-x['begin'])/1e6 for x in rows),
                itl_ms=gap/1e6/delta if delta else '',active_gbps=pooled(ev),
                ttft_branch=rules['ttft'],itl_branch=rules['itl'],cost_branch=rules['cost'],
                reorders=sum(x['changed']for x in moves),head_changes=sum(x['overtake']for x in moves),
                forbidden=sum(x['protected']for x in moves),
                pauses_busy=sum(e['event']=='pause' and e['running']>0 for e in ev),
                wire_checks=sum(e['event']=='load' and bool(e['checked'])for e in ev),
                tail_checks=sum(e['event']=='tail' and e['checked']for e in ev)),moves,details


def verify():
    assert __debug__, 'Run with assertions enabled'
    for line in (REPORT/'raw.sha256').read_text().splitlines():
        digest,key=line.split('  ')
        assert sha(RAW/key)==digest,key
    cfg=load(RAW/'experiment.json')
    assert (cfg['gbps'],cfg['w'],cfg['alpha'],cfg['beta'],cfg['window_s'])==(1,3,.9,.85,10)
    platform=load(RAW/'platform.json')
    assert all(arm['scheduler']=='ride_ppd.scheduler.Priority' and arm['async_scheduling'] and
               arm['kv_tokens']==129920 for arm in platform['instances'].values())
    assert platform['experiment_sha256']==sha(RAW/'experiment.json')
    assert platform['bytes_per_token']==BYTES and len(platform['instances'])==4
    with tempfile.TemporaryDirectory() as root:
        build(Path(root))
        for key,digest in platform['source'].items():
            assert sha(Path(root)/key)==digest,key
        assert sha(Path(root)/'experiment.json')==platform['experiment_sha256']
        (Path(root)/'platform.json').write_bytes((RAW/'platform.json').read_bytes())
        variant=load(RAW/'phases/boundary/source.json')
        assert configure(Path(root),True)==variant['ride_ppd/policy.py']
        assert sha(Path(root)/'boundary.py')==variant['boundary.py']
        assert configure(Path(root),False)==platform['source']['ride_ppd/policy.py']
    attestation={}
    for p in (RAW/'phases').glob('*/config.json'):
        c=load(p)
        receipt=load(p.with_name('ready.json'))
        assert c['experiment']==cfg and receipt['executor']=='local' and receipt['ready']
        assert receipt['identity']['configuration_sha256']==sha(p)
        assert receipt['status']['model']==c.get('model_sha256')
        attestation[sha(p)]=(c.get('model_sha256'),c.get('empty_window')=='latest_observation')
    return cfg,attestation

def main():
    cfg,attestation=verify()
    checks=[]
    models={}
    for arm,path in [('prof02','pilot.json'),('prof03','initial/model.json'),('prof04','model04.json'),('prof05','before_guard/model.json'),('prof06','model.json')]:
        doc,cases=fit(OUT/arm)
        assert doc==load(RAW/path)
        for kind in ('pre','history','increment'):
            print(arm,kind,error([r for r in cases if r['kind']==kind]))
        models[sha(RAW/path)]=doc
        checks.extend(cases)
    write('holdout',checks)
    summary=[]
    permutations=[]
    ledger=[]
    for d in sorted(OUT.iterdir()):
        status=load(d/'case.json')['status']
        doc=models[status['model']] if status['model'] else None
        result,moves,entries=describe(d,doc,cfg,attestation)
        summary.append(result)
        permutations.extend(moves)
        ledger.extend(entries)
        print(result['arm'],result['completed'],'ok')
    final_queue=[x for x in permutations if x['id'].startswith('order04-')]
    assert all(any(x['worker']==j and x['overtake'] for x in final_queue)for j in cfg['slots'])
    assert any(x['protected'] for x in final_queue)
    assert set((x['rule'],x['worker'][0]) for x in ledger if x['id'].startswith('pressure03-'))=={
        ('ttft','P'),('itl','D'),('cost','D'),('cost','P')}
    for arm in ('overlap02','concurrent01'):overlap(OUT/arm)
    assert {r['arm']for r in summary if r['op']=='ampd'}=={'share03','carry01'}
    assert all(load(OUT/a/'case.json')['status']['model']==sha(RAW/'model.json')
               for a in ('pressure03','order04','share03','carry01'))
    write('boundary',[boundary_counts(OUT/a,cfg) for a in ('share03','carry01')])
    write('summary',summary)
    write('queues',permutations)
    write('decisions',ledger)
    for row in summary:
        if row['op']!='ampd':continue
        assert row['completed']==452 and row['sessions']==100 and row['history_bytes']>0
        selected=[r for r in ledger if r['id'].startswith(row['arm']+'-')]
        links,slices=natural(OUT/row['arm'],selected,load(RAW/'model.json'))
        write(row['arm']+'-link',links)
        write(row['arm']+'-metrics',slices)
        print(row)
        print('selected P with empty window, and also backlogged',Counter(
              bool(r['pending'])for r in selected if r['rule']=='ttft' and r['selected_n']==0))
        print('rules',Counter((r['rule'],r['worker'][0])for r in selected))
        print('natural prefill',error(selected))
        print('history',sum(x['hist'] for x in selected),'prefill',sum(x['p_work']+x['d_first_step']for x in selected))

if __name__=='__main__':main()
