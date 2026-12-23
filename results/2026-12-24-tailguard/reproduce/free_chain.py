"""Independent online prefix ledgers for the public 16-token FreeInference block trace.
No serving or latency extrapolation. All fields in scratch are derived counts and categories.
"""
from free_fetch import files
from pathlib import Path
import json,io,sys,random
from collections import Counter
import numpy as np
import zstandard as zstd
import pyarrow as pa
import pyarrow.parquet as pq

CUTS=(128,256,512,1024,2048,4096,8192,16384,32768)
# (W, available prefix) measured in complete 16-token blocks, with the partial final block absent.
def look(pool,r):
    pos=0
    for j in range(0,len(r),2):
        key=(pos,r[j]);count=r[j+1];have=pool.get(key,0)
        if have<count:return pos+have
        pos+=count
    return pos

def put(pool,r):
    pos=0
    for j in range(0,len(r),2):
        key=(pos,r[j]);count=r[j+1]
        if count>pool.get(key,0):pool[key]=count
        pos+=count

def adjacent(a,b):
    pos=0
    for j in range(0,min(len(a),len(b)),2):
        if a[j]!=b[j]:break
        pos+=min(a[j+1],b[j+1])
        if a[j+1]!=b[j+1]:break
    return pos

def flatten(a):
    return np.array([v for j in range(0,len(a),2) for v in range(a[j],a[j]+a[j+1])],dtype=np.int64)

def direct(a,b):
    end=min(len(a),len(b));diff=a[:end]!=b[:end]
    return int(diff.argmax()) if diff.any() else end

def encode(arr):
    out=[]
    for v in arr:
        if out and v==out[-2]+out[-1]:out[-1]+=1
        else:out.extend([v,1])
    return out

def test():
    rng=random.Random(7316)
    # Even if the same number occurs outside the common prefix, exact trie-prefix
    # uniqueness is required. Fresh suffix identities here implement chained IDs.
    for _ in range(20):
        q={};lines=[[]];t=1
        for i in range(100):
            a=rng.choice(lines);l=rng.randrange(len(a)+1)
            n=rng.randrange(1,23)
            b=a[:l]+list(range(t,t+n));t+=n+rng.randrange(4)
            r=encode(b)
            assert look(q,r)==max(direct(np.array(v),np.array(b)) for v in lines)
            assert adjacent(encode(lines[-1]),r)==direct(np.array(lines[-1]),np.array(b))
            put(q,r);lines.append(b)
    # Validate every sampled application-level lookup by a separate token-block prefix comparison.

def read(scratch,meta):
    sess=0
    weeks={w:j+1 for j,w in enumerate(sorted({e['path'].split('/')[1] for e in meta}))}
    for i,rec in enumerate(meta,1):
        wk=weeks[rec['path'].split('/')[1]]
        with io.BufferedReader(zstd.open(scratch/f'{i:03}.jsonl.zst','rb')) as f:
            for line in f:
                sess+=1
                yield sess,wk,i,json.loads(line)

def valid(u):
    return (u.get('model') and u.get('provider') and u.get('finish') in ('stop','tool_calls')
            and u.get('out') and u['out']>0 and u.get('inp') and u['inp']>0
            and u['r'] and u['start'] is not None and u['end'] is not None
            and u['end']>=u['start'])

def segments(seq,strict=True):
    # Do not allow any unavailable completion or overlapping arrival in a retained run.
    current=[];latest=-10**16
    for u in seq:
        ok=bool(valid(u))
        if current and (not ok or u['start']<latest or u['model']!=current[-1]['model'] or
                          (strict and u['provider']!=current[-1]['provider'])):
            yield current;current=[]
        if ok:current.append(u)
        if u['end'] is not None:latest=max(latest,u['end'])
    if current:yield current

def features(items,meta,check):
    pool={};part={n:{} for n in CUTS}
    # Coarser checkpoints, threshold 2048, computed from the same exact visible past.
    gp={};ap={};prev=None
    count=0;units=0;history=[];avail={n:[] for n in (512,2048)}
    ledger={n:[0,0] for n in CUTS}
    for j,u in enumerate(items):
        r=u['r'];W=16*sum(r[1::2]);m=16*look(pool,r)
        a=16*adjacent(prev['r'],r) if prev else 0
        assert a<=m<=W
        d=W-m
        grid_d=W-(m//2048)*2048
        extension=bool(prev and a==prev_W and u['change']=='append')
        optimistic=d-(min(d,prev['out']) if extension else 0)
        if check and j<24:
            arr=flatten(r)
            assert a==16*(direct(arr,history[-1]) if history else 0)
            assert m==16*max((direct(arr,v) for v in history),default=0)
            count+=len(history);units+=1
            for n in avail:
                assert look(part[n],r)==max((direct(arr,v) for v in avail[n]),default=0)
                count+=len(avail[n])
                if not j or d>n:avail[n].append(arr)
            history.append(arr)
        lag={}
        for n,P in part.items():
            add=0
            if j and d<=n:
                ledger[n][0]+=d
            else:
                ma=16*look(P,r);assert ma<=m
                add=m-ma;put(P,r);ledger[n][1]+=add
            assert ledger[n][1]<=ledger[n][0]
            lag['extra'+str(n)]=add
        grid_extra=0
        if not j or grid_d>2048:
            hit=16*look(gp,r)
            grid_extra=(m//2048-hit//2048)*2048;put(gp,r)
        opt_extra=0
        if not j or optimistic>2048:
            opt_extra=m-16*look(ap,r);put(ap,r)
        put(pool,r)
        base=dict(**meta,j=j,step=u['i'],kind=str(u['kind']),model=str(u['model']),
               change=str(u['change']),cause=str(u['cause']),link=str(u['link']),
               W=W,prompt=u['inp'],roles=u['roles'],out=u['out'],cached=u['cached'] if u['cached'] is not None else -1,
               adj=a,adjW=prev_W if j else 0,best=m,new=d,grid=grid_d,grid_extra=grid_extra,
               optimistic=optimistic,opt_extra=opt_extra,gap=(u['start']-prev['end']) if prev else 0,
               original_entry=u['i']==0,
               last=j==len(items)-1,exact_extension=extension,**lag)
        if j:assert base['gap']>=0
        prev=u;prev_W=W
        yield base
    if count:yield dict(test_count=count,units=units)

def main():
    test()
    manifest,scratch=map(Path,sys.argv[1:3]);meta=files(manifest)
    counts=Counter();seg=0;batch=[];writer=None;fields=None
    strict='--relax-provider' not in sys.argv
    path=scratch/('chain.parquet' if strict else 'model.parquet')
    def flush():
        nonlocal writer,batch
        if not batch:return
        t=pa.Table.from_pylist(batch)
        if writer is None:writer=pq.ParquetWriter(path,t.schema,compression='zstd')
        writer.write_table(t);batch=[]
    for sid,wk,i,q in read(scratch,meta):
        counts['sessions']+=1;counts['requests']+=len(q['items'])
        counts['root']+=int(q['depth']==0)
        counts['root_req']+=len(q['items']) if not q['depth'] else 0
        seq=q['items'];cut=list(segments(seq,strict))
        for g in cut:
            seg+=1
            info=dict(session=sid,week=wk,shard=i,seg=seg,n=len(g),slen=len(seq),harness=str(q['harness']),
                      primary=q['depth']==0,complete=len(g)==len(seq))
            for body in features(g,info,seg%103==1):
                if 'test_count' in body:
                    counts['tested_pairs']+=body['test_count'];counts['tested_nodes']+=body['units']
                else:
                    batch.append(body)
                    counts['valid']+=1;counts['child']+=int(body['j']>0)
                    if len(batch)>=30000:flush()
        if sid%2000==0:print(sid,dict(counts),flush=True)
    flush()
    if writer:writer.close()
    counts['segments']=seg
    path.with_suffix('.counts').write_text(json.dumps(dict(counts)),encoding='utf-8')
    print(path,counts,flush=True)
if __name__=='__main__':main()