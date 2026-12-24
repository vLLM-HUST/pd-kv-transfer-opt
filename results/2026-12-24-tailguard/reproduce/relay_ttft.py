"""Scratch-only join of gateway time-to-first-token and stream flag.
Run python -B relay_ttft.py SCRATCH OUT. No absolute clocks or IDs exported.
Fast JSON parser skips numeric block_ids inside each release line.
"""
from pathlib import Path
import zstandard as zstd
from free_fetch import files,valid
import sys,json,io
import pyarrow.parquet as pq
import numpy as np
from collections import Counter
import array

def split_rows(path):
    key=b'"block_ids":['
    with io.BufferedReader(zstd.open(path,'rb'),buffer_size=2**20) as f:
        for record in f:
            s=0;z=bytearray()
            while True:
                k=record.find(key,s)
                if k<0:break
                k+=len(key);z.extend(record[s:k])
                s=record.index(b']',k)
            z.extend(record[s:])
            yield json.loads(z)
def all_nodes(q):
    yield q
    for v in q['requests']:
        for t in (v.get('tool_calls') or []):
            z=t.get('subagent')
            if z:yield from all_nodes(z)
def main():
    scratch,out=map(Path,sys.argv[1:3])
    source=scratch/'free';dest=scratch/'free_reduced'
    table=pq.read_table(dest/'chain.parquet',columns="session step primary n prompt out j cached".split(),
                        use_threads=False).to_pandas()
    table=table[table.primary & table.n.gt(1)].copy()
    check=table[['session','step','prompt','out','cached']].values
    counts=Counter()
    times=np.full((len(check),5),-1,dtype=np.int64)
    sid=idx=0;partitions={}
    for i,rec in enumerate(files(out/'free_shards.csv'),1):
        p=source/rec['path'];assert valid(p,rec)
        for obj in split_rows(p):
            sid+=1
            g=obj['requests']
            while idx<len(check) and check[idx][0]==sid:
                _,j,w,o,c=check[idx]
                r=g[j];m=r['provider_tokens']
                assert m['prompt']==w and m['completion']==o and (m.get('cached') if m.get('cached') is not None else -1)==c
                k=(r['model'],r['provider'])
                cluster=partitions.setdefault(k,len(partitions))
                ttft=r.get('ttft_ms')
                if ttft is not None:assert int(ttft)==ttft
                times[idx]=(int(ttft) if ttft is not None else -1,int(bool(r.get('stream'))),
                    r['end_ms']-r['start_ms'],cluster,int((int(r['start_ms'])//1000)%(24*3600)))
                idx+=1
            sid+=sum(1 for _ in all_nodes(obj))-1
        if not i%15:print(i,sid,idx,flush=True)
    assert idx==len(check)==1179247 and sid==14036
    np.save(dest/'gateway.npy',times,allow_pickle=False)
    print(sid,idx,len(partitions),(times[:,0]<0).sum(),times[:,1].sum())
if __name__=='__main__':main()
