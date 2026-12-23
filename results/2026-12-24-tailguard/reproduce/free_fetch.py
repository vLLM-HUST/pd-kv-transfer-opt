"""Fetch pinned public CC BY 4.0 FreeInference Agentic Trace to a separate local cache.
The default only validates file contents, --fetch enables network reads. No model data.
"""
import argparse,csv,hashlib,concurrent.futures,time,re
from pathlib import Path

REV='bb26cf72c9c20f2b05f765d88548156a74d3c253'
ROOT='https://huggingface.co/datasets/harvardMadsys/freeinference_agentic_trace/resolve/'+REV+'/'
def files(manifest):
    with manifest.open(encoding='utf-8') as f:spec=list(csv.DictReader(f))
    assert len(spec)==119 and sum(int(r['size']) for r in spec)==437277111
    for r in spec:
        assert r['revision']==REV
        assert re.fullmatch(r'release/\d{4}-\d\d-\d\d_\d{4}-\d\d-\d\d/traces/\d{4}-\d\d-\d\d\.jsonl\.zst',r['path'])
    return spec
def valid(path,rec):
    return (path.is_file() and path.stat().st_size==int(rec['size']) and
            hashlib.sha256(path.read_bytes()).hexdigest()==rec['sha256'])
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('manifest',type=Path);ap.add_argument('cache',type=Path)
    ap.add_argument('--fetch',action='store_true')
    a=ap.parse_args()
    spec=files(a.manifest)
    def getfile(rec):
        dest=a.cache/rec['path']
        if valid(dest,rec):return 'ok'
        if not a.fetch:raise ValueError('Missing or invalid shard '+dest.name)
        import requests
        dest.parent.mkdir(parents=True,exist_ok=True)
        for i in range(5):
            try:
                response=requests.get(ROOT+rec['path'],timeout=(10,95))
                response.raise_for_status()
                d=response.content
                assert len(d)==int(rec['size']) and hashlib.sha256(d).hexdigest()==rec['sha256']
                dest.write_bytes(d)
                assert valid(dest,rec)
                return 'ok'
            except (requests.RequestException,AssertionError) as e:
                if i==4:
                    print('Not fetched',rec['path'],type(e).__name__,flush=True)
                    return 'failed'
                time.sleep(1+i*2)
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        n=0
        for idx,status in enumerate(pool.map(getfile,reversed(spec)),1):
            n+=int(status=='ok')
            if idx==1 or idx%10==0 or idx==len(spec):print(idx,n,flush=True)
    assert n==len(spec)
if __name__=='__main__':main()