"""Recompute EXP1 from the shareable traces with Python 3.11+."""
import argparse
import csv
import gzip
import hashlib
import io
import json
import sys
from pathlib import Path
from collections import defaultdict

from verify import read,verify,stamps,index,BYTES,effective_mode
from compare_plan import compare
from network import network
from metrics import requests,system,devices
from decompose import sessions,overlap,interruptions

ROOT=Path(__file__).resolve().parents[1]/'results'/'2026-12-30-exp1-flex'

def write(path, rows):
    buf=io.StringIO()
    writer=csv.DictWriter(buf,fieldnames=list(rows[0]),lineterminator='\n')
    writer.writeheader()
    for r in rows:
        writer.writerow({k:round(v,7) if isinstance(v,float) else v for k,v in r.items()})
    data=buf.getvalue().encode()
    if path.suffix==".gz":data=gzip.compress(data,mtime=0)
    path.write_bytes(data)

def check_deploy(raw):
    config=(raw/'phases/exp1/config.json').read_bytes()
    sha=hashlib.sha256(config).hexdigest()
    ready=json.loads((raw/'phases/exp1/ready.json').read_bytes())
    assert ready['ready'] and ready['executor']=='local' and ready['identity']['configuration_sha256']==sha
    job=json.loads(config)
    assert job['transport']=='resident_suffix' and job['experiment']==json.loads((raw/'experiment.json').read_bytes())
    assert job['experiment']['gbps']==1
    platform=json.loads((raw/'platform.json').read_bytes())
    assert platform['bytes_per_token']==BYTES
    def signature(path):
        return hashlib.sha256(path.read_bytes().replace(b'\r\n',b'\n')).hexdigest()
    assert platform['experiment_sha256']==signature(raw/'experiment.json')
    here=Path(__file__).resolve().parent
    for relative,digest in platform['source'].items():
        module=here/Path(relative).name
        source=module if module.exists() else here.parent/'ride-ppd'/relative
        assert digest==signature(source),source
    for k,inst in platform['instances'].items():
        assert inst['kv_tokens']==inst['layout']['shape'][0]*128
        assert inst['transfer']['kv_connector']=='HostTCP'
        assert inst['flags']['--tensor-parallel-size']=='1'
    return sha

def main(root=ROOT,partial=False):
    assert __debug__ and sys.byteorder=='little'
    raw=root/'raw'
    sha=check_deploy(raw)
    # All raw files are also verified on the CPU archive before publication.
    manifest=root/'raw.sha256'
    if not partial and manifest.exists():
        listed=set()
        for line in manifest.read_text().splitlines():
            digest,name=line.split('  ')
            path=root/name
            assert path.is_relative_to(raw) and '..' not in path.parts
            assert hashlib.sha256(path.read_bytes()).hexdigest()==digest,path
            listed.add(path)
        assert listed=={p for p in raw.rglob('*') if p.is_file()}
    destination=root/'tables'
    destination.mkdir(exist_ok=True)
    output=defaultdict(list)
    configs=[]
    arms={}
    answers={}
    for d in sorted((raw/'out').iterdir()):
        if not (d/'done').is_file():continue
        rows,ev,m=read(d)
        arm=m['arm']
        assert arm==d.name
        times=stamps(d,rows)
        result=verify(rows,ev,m,times)
        h,=[e for e in ev if e['event']=='begin']
        assert h['config']==sha and h['transport']=='resident_suffix'
        ix=index(ev)
        assert m['mode']==h['mode']==m['status']['mode']
        if effective_mode(m)=='probe':
            assert len(m['checks'])==14
            lookup={r['id']:r for r in rows}
            for c in m['checks']:
                a,b=lookup[c['rid']],lookup[c['ref']]
                assert a['answer']==b['answer'] and a['prompt']==b['prompt']
                assert c['first'] and c['equal']==16
                output['probe'].append(dict(**c,n=a['n'],matched=a['answer']==b['answer']))
            assert sum(e['event']=='repair' for e in ev)==1
            continue
        assert arm[2]==effective_mode(m) and arm[:2]==m['work']
        assert result==json.loads((d/'summary.json').read_bytes())
        configs.append(m)
        network_result,flows,win=network(m,ix,result)
        q,place=requests(m,rows,ix,times,ev)
        assert sum(x['wire_bytes'] for x in q)==result['kv']
        stats,groups=system(m,q,result)
        inst,batches=devices(m,ev,place,result['seconds'])
        output['sessions'].extend(sessions(m,q))
        output['overlap'].extend(overlap(m,ev,q,batches))
        output['interruptions'].extend(interruptions(m,ev,q,times))
        arms[arm]=q
        answers.update((r["id"],r["answer"]) for r in rows)
        print(arm,stats['out'],round(stats['seconds'],2),round(stats['throughput'],2),
              round(stats['ttft_s'],3),round(stats['tpot_ms'],2),round(stats['within30_pct'],2),
              network_result['bytes'],sum(x['lost_apc_tokens'] for x in inst),flush=True)
        for name,data in [('overall',[stats]),('latency',groups),('devices',inst),('batch',batches),
              ('network',[network_result]),('flows',flows),('link_seconds',win),
              ('requests',q),('work',place)]:
            output[name].extend(data)
    if not partial:
        assert set(arms)>={w+x+k for w in ('W1','W2') for x in 'ABCDE'
                           for k in (['1','2'] if x in 'CDE' else ['1'])}
        assert len(output['probe'])==14
    output['plans']=compare(root,configs)
    for a,q in sorted(arms.items()):
        if a[2]!='C':continue
        other=a[:2]+'D'+a[3:]
        if partial and other not in arms:continue
        by_id={(x['session'],x['turn']):x for x in arms[other]}
        for x in q:
            z=by_id[x['session'],x['turn']]
            assert (x['wire_bytes'],x['dest'][1:])==(z['wire_bytes'],z['dest'][1:])
            if x['cohort']=='other':assert x['path']==z['path'] and x['dest']==z['dest']
            else:assert x['path']=='D' and z['path']=='P'
            output['paired'].append(dict(work=a[:2],rep=int(a[3:]),session=x['session'],turn=x['turn'],
                cohort=x['cohort'],bytes=x['wire_bytes'],same_answer=answers[x['id']]==answers[z['id']],
                **{'diff_'+k:z[k]-x[k] if x[k] is not None else None for k in ('ttft_s','tpot_ms','e2e_s','end_s')}))
    if not partial:assert 'W2F1' in arms
    if 'W2F1' in arms:
        target={(r['session'],r['turn']):r for r in arms['W2D1']}
        for r in arms['W2F1']:
            x=target[r['session'],r['turn']]
            assert r['dest']==x['dest'] and r['wire_bytes']==0 and r['path']==x['dest'][0]
            assert (r['path']!=x['path'])==(x['path']=='PD')
    for name,records in output.items():
        if not records:continue
        write(destination/(name+('.csv.gz' if name in ('work','requests','flows','link_seconds','paired') else '.csv')),records)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,default=ROOT)
    parser.add_argument('--partial',action='store_true')
    args=parser.parse_args()
    main(args.root,args.partial)
