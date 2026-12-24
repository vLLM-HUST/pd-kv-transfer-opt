"""Read compressed public FreeInference shards into a compact, private scratch directory.
No prompt, message, tool argument, user identifier, task identifier, or raw absolute clock is saved.
Runs of consecutive block IDs are simply a lossless encoding of the 16-token block sequence.
"""
import sys,io,json,zstandard as zstd
from pathlib import Path
import numpy as np
from collections import Counter
from free_fetch import files,valid

def encode(fragment,check):
    if not fragment:return b'[]'
    vals=np.fromstring(fragment,dtype=np.int64,sep=',')
    assert len(vals)==fragment.count(b',')+1 and vals.min()>=0
    starts=np.flatnonzero(np.diff(vals)!=1)
    out=[];last=0
    for t in starts:
        cut=int(t+1);out.extend((int(vals[last]),cut-last));last=cut
    out.extend((int(vals[last]),len(vals)-last))
    if check:
        assert json.loads(b'['+fragment+b']')==[int(v) for j in range(0,len(out),2) for v in range(out[j],out[j]+out[j+1])]
    return json.dumps(out,separators=(',',':')).encode()

def records(path,chunk=2**22):
    key=b'"block_ids":[';n=0
    # Yields one complete session; only the much smaller RLE representation is buffered.
    with path.open('rb') as f,zstd.ZstdDecompressor().stream_reader(f) as z:
        remain=b'';buf=bytearray()
        while True:
            piece=z.read(chunk);data=remain+piece
            if not data:break
            p=0;sz=len(data);limit=sz if not piece else max(0,sz-len(key))
            nl=data.find(b'\n',p)
            while p<limit:
                q=data.find(key,p,nl if nl>=0 else sz)
                if q>=0:
                    a=q+len(key)
                    b=data.find(b']',a)
                    if b<0:
                        assert piece and sz-q<32*1024**2
                        buf.extend(data[p:q]);p=q;break
                    assert nl<0 or b<nl
                    buf.extend(data[p:a-1]);buf.extend(encode(data[a:b],n%1024==0));n+=1
                    p=b+1;continue
                if nl<0 or nl>=limit:
                    buf.extend(data[p:limit]);p=limit;break
                buf.extend(data[p:nl])
                if buf:
                    yield json.loads(buf);buf.clear()
                p=nl+1;nl=data.find(b'\n',p)
            remain=data[p:]
            if not piece:break
        if buf:yield json.loads(buf)

def reduce_one(item,depth,stats):
    stats['sessions']+=1
    if depth==0:stats['main']+=1
    rows=[]
    sub=[]
    anchor=item.get('start_ms') or 0
    for i,r in enumerate(item['requests']):
        stats['requests']+=1
        stats['root_requests']+=int(depth==0)
        seq=r.get('block_ids')
        if seq is None:stats['missing']+=1;seq=[]
        assert len(seq)%2==0 and all(v>=1 for v in seq[1::2])
        stats['block_count']+=sum(seq[1::2])
        stats['run_count']+=len(seq)//2
        provider=r.get('provider_tokens') or {}
        role=r.get('role_tokens') or {}
        tr=r.get('mutation') or {}
        start=r.get('start_ms');end=r.get('end_ms')
        z=dict(i=i,model=r.get('model'),provider=r.get('provider'),kind=r.get('step_trigger'),
                 finish=r.get('finish_reason'),link=r.get('link_reason'),turn=r.get('turn_index'),
                 start=None if start is None else start-anchor,end=None if end is None else end-anchor,
                 inp=provider.get('prompt'),out=provider.get('completion'),cached=provider.get('cached'),
                 roles=sum(v or 0 for v in role.values()),change=tr.get('transition'),cause=tr.get('cause'),r=seq)
        rows.append(z)
        for c in (r.get('tool_calls') or []):
            stats['calls']+=1
            if c.get('subagent'):sub.append(c['subagent'])
    yield dict(depth=depth,harness=item.get('harness'),items=rows)
    for e in sub:yield from reduce_one(e,depth+1,stats)

def test():
    from tempfile import TemporaryDirectory
    t=[[],[3],[1,3,8,7,9,10],[11,12,13,6,7,5,8,9,10],list(range(24))]
    b=b''.join(json.dumps({'n':i,'r':{'a':5,'block_ids':v},'block_ids':v},separators=(',',':')).encode()+b'\n' for i,v in enumerate(t))
    with TemporaryDirectory() as z:
        f=Path(z)/'check.zst'
        f.write_bytes(zstd.ZstdCompressor().compress(b))
        for chunk in range(8,130):
            res=list(records(f,chunk))
            assert len(res)==len(t)
            for z,u in zip(res,t):
                v=z['r']['block_ids']
                assert v==z['block_ids'] and u==[i for p,q in zip(v[::2],v[1::2]) for i in range(p,p+q)]

def main():
    test()
    manifest,cache,target=map(Path,sys.argv[1:4])
    target.mkdir(parents=True,exist_ok=True)
    spec=files(manifest);total=Counter()
    for k,rec in enumerate(spec,1):
        f=cache/rec['path']
        assert valid(f,rec)
        dest=target/f'{k:03}.jsonl.zst';entry=dest.with_suffix('.counts')
        if entry.exists() and dest.exists():
            stat=Counter(json.loads(entry.read_bytes()))
        else:
            stat=Counter()
            with dest.open('wb') as sink,zstd.ZstdCompressor(level=3).stream_writer(sink) as z:
                for raw in records(f):
                    for q in reduce_one(raw,0,stat):
                        z.write(json.dumps(q,separators=(',',':')).encode()+b'\n')
            entry.write_text(json.dumps(dict(stat)),encoding='utf-8')
        total+=stat
        if k%5==0 or k==1 or k==len(spec):print(k,dict(total),flush=True)
if __name__=='__main__':main()