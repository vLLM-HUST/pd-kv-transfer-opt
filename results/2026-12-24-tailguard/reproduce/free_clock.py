"""Read only the top-level time boundaries from already downloaded public shards.
Store a week-local offset per top-level record in private scratch. No identity or absolute time is exported.
"""
from pathlib import Path
import sys,re,numpy as np,json
import zstandard as zstd
from free_fetch import files,valid

def top_clocks(f):
    # Header precedes the large request list. No session text or identifier is retained.
    with zstd.open(f,'rb') as stream:
        prefix=b''
        while True:
            b=stream.read(4*1024*1024)
            if not b:break
            p=0
            while p<len(b):
                z=b.find(b'\n',p);e=z if z>=0 else len(b)
                if len(prefix)<2048:prefix+=b[p:min(e,p+2048-len(prefix))]
                if z!=-1:
                    if prefix:
                        assert b'"requests":[' in prefix
                        head=prefix.split(b'"requests":[')[0]
                        start,end=map(int,re.findall(rb'"(?:start|end)_ms":(\d+)',head))
                        assert start<=end
                        yield start
                    prefix=b'';p=e+1
                else:break
        if prefix:
            head=prefix.split(b'"requests":[')[0]
            times=re.findall(rb'"(?:start|end)_ms":(\d+)',head)
            assert len(times)==2;yield int(times[0])
def main():
    manifest,raw,scratch=map(Path,sys.argv[1:4]);spec=files(manifest)
    times=[];labels=[];offsets=[]
    for i,rec in enumerate(spec,1):
        r=raw/rec['path'];assert valid(r,rec)
        v=list(top_clocks(r))
        assert len(v)==json.loads((scratch/f'{i:03}.jsonl.counts').read_bytes())['main']
        times.extend(v);labels.extend([rec['path'].split('/')[1]]*len(v))
        if i%10==0:print(i,len(times),flush=True)
    assert len(times)==12002
    tm=np.array(times);a=np.array(labels)
    for k in np.unique(a):
        tm[a==k]-=np.min(tm[a==k])
    np.save(scratch/'start_offsets.npy',tm,allow_pickle=False)
    print(len(times),len(set(labels)),flush=True)
if __name__=='__main__':main()