"""Export only completed arms, without prompts, credentials or service logs.

D writes the list of request ids for P. A batch never interrupts the service.
Run from the service directory. Send spec JSON to P on stdin.
"""
from array import array
from collections import Counter,defaultdict
import gzip
from hashlib import sha256
import json
from pathlib import Path
import re
import sys
import tarfile
import time


def gz(data):
    return gzip.compress(data, compresslevel=6, mtime=0)


def line(obj):
    return (json.dumps(obj, separators=(',', ':'))+'\n').encode()


def snapshot(role, batch, names):
    assert role in 'PD' and len(role)==1 and re.fullmatch('[a-zA-Z0-9_]+',batch)
    dest=Path('dump')/batch/role
    dest.mkdir(exist_ok=True, parents=True)
    saved={}
    def save(file, b):
        assert '..' not in file and not file.startswith('/')
        path=dest/file
        path.parent.mkdir(exist_ok=True,parents=True)
        path.write_bytes(b)
        saved[file]=sha256(b).hexdigest()
    if role=='D':
        spec={'ids':{},'P':[],'lo':10**20,'hi':0,'arms':names}
        for name in names:
            assert re.fullmatch('[a-zA-Z0-9_]+',name)
            root=Path('out')/name
            assert (root/'done').is_file(), name
            b=(root/'client.jsonl').read_bytes()
            for v in map(json.loads,b.splitlines()):
                if 'id' not in v:
                    continue
                assert v['state']=='done' and v['id'] not in spec['ids']
                if v.get('whole_site')=='P':
                    assert 'p_id' not in v and v['local']
                    spec['P'].append([v['id'],v['d_id']])
                else:
                    spec['ids'][v['id']]=v['d_id']
                if 'p_id' in v:
                    spec['P'].append([v['id'],v['p_id']])
                spec['lo']=min(spec['lo'],v['start'])
                spec['hi']=max(spec['hi'],v['end'])
            save(name+'/client.jsonl.gz',gz(b))
            for f in ('config.json','result.json','decisions.json','extra.json'):
                if (root/f).is_file():
                    save(name+'/'+f,(root/f).read_bytes())
        (dest.parent/'index.json').write_bytes(line(spec))
    else:
        spec=json.load(sys.stdin)
    lookup=spec['ids'] if role=='D' else dict(spec['P'])
    api=set(lookup.values())
    def has(rid):
        return rid.split('-0-')[0] in api
    counts=Counter()
    ev=bytearray()
    pre=defaultdict(lambda:defaultdict(list))
    for path in sorted(Path('.').glob('events-*.jsonl')):
        with path.open('rb') as f:
            for data in f:
                if not data.endswith(b'\n'):
                    break
                # Skip previous complete windows without parsing the batches.
                tag=data.find(b'"ts_ns":')
                if tag>=0 and b'"event":"layout"' not in data[:60]:
                    t=int(data[tag+8:data.index(b',',tag+8)])
                    if not spec['lo']-2_000_000_000<=t<=spec['hi']+2_000_000_000:
                        continue
                e=json.loads(data)
                k=e['event']
                assert e['instance'][0]==role
                if k=='before_force':
                    if role=='P' and e['request'] in lookup and e['request'].startswith('checksite'):
                        pre[e['request']][path].append(e['token'])
                    continue
                if 'request' in e:
                    if not has(e['request']):continue
                elif k in ('sample_step','schedule'):
                    members=(list(e.get('scheduled',{}))+list(e.get('running',[]))+
                             list(e.get('waiting',{}))+list(e.get('batch',{})))
                    if not any(has(i) for i in members) and not any(i in lookup for i in e.get('requests',[])):
                        continue
                elif k!='layout':
                    raise KeyError(k)
                ev.extend(data)
                counts[k]+=1
    save('events-'+role+'.jsonl.gz',gz(bytes(ev)))
    if pre:
        # P generation diagnostics: save only paired hashes and positions.
        comparison=[]
        for i in sorted(pre):
            if not i.startswith('checksitekeep'):continue
            j=i.replace('checksitekeep','checksiteref',1)
            (u,v),(r,s)=pre[i].values(),pre[j].values()
            assert u==v and r==s and len(u)==len(r)>0
            comparison.append(dict(test=i,ref=j,n=len(u),
                test_sha=sha256(array('I',u).tobytes()).hexdigest(),
                ref_sha=sha256(array('I',r).tobytes()).hexdigest(),
                zeros=u.count(0),ref_zeros=r.count(0),
                disagree=[t for t,(a,b) in enumerate(zip(u,r)) if a!=b]))
        assert len(pre)==2*len(comparison)==len(lookup)
        save('producer-comparison.json',line(comparison))
    fb=bytearray()
    keys=set()
    for log in sorted(Path('.').glob(role+'?.log')):
        with log.open(errors='replace') as f:
            for row in f:
                if 'ROUND4_TF_INPUT_CHECK {' not in row:
                    continue
                obj=json.JSONDecoder().raw_decode(row.split('ROUND4_TF_INPUT_CHECK ')[1])[0]
                if obj['request_id'] not in lookup:
                    continue
                assert set(obj)=={'request_id','all_consumed_tokens_match','input_token_mismatches','input_tokens_checked'}
                obj['instance']=log.stem
                obj['rank']=int(re.search(r'Worker_TP(\d+)',row)[1])
                keys.add((obj['request_id'],obj['rank']))
                fb.extend(line(obj))
    assert len(keys)==2*len(lookup),(len(keys),len(lookup))
    save('feedback-'+role+'.jsonl.gz',gz(bytes(fb)))
    sources=['host_tcp.py','staging.py','hybrid.py','block_diag.py','launch.py',
             'cohort.py','repair.py','producer_phase.py','delayed.py','session_cache.py','state_probe.py','consumer_overlay.py','packed_state.py']
    if Path('deployment.json').is_file():
        save(role+'-overlay.json',Path('deployment.json').read_bytes())
    if role=='D':
        sources+=['driver.py','policy.py','replay.py','profile_pair.py','ppd_decision_engine.py',
                  'placement.py','numeric.py','state_probe.py','consumer_overlay.py']
    manifest=dict(arms=spec['arms'],rate_at_export=Path('rate').read_text().strip(),
        count=dict(counts),calls=len(lookup),hash_at_export={p:sha256(Path(p).read_bytes()).hexdigest()
            for p in sources if Path(p).is_file()})
    save(role+'.json',line(manifest))
    checks=role+'.sha256'
    (dest/checks).write_text(''.join(h+'  '+p+'\n' for p,h in sorted(saved.items())))
    target=dest.parent/(role+'.tgz')
    with tarfile.open(target,'w:gz',compresslevel=1) as tar:
        for p in sorted(list(saved)+[checks]):
            tar.add(dest/p,arcname=p)
    print(role,batch,len(lookup),counts,target.stat().st_size,sha256(target.read_bytes()).hexdigest(),flush=True)


if __name__=='__main__':
    snapshot(sys.argv[1],sys.argv[2],sys.argv[3:])
