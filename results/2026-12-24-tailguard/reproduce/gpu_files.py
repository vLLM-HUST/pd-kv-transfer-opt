"""Fetch immutable files of the DecompBench and P/D study artifacts.
The default is verification only. No upstream code, weights or private data are used.
python -B gpu_files.py SCRATCH OUT {decomp,pds} [--download]
A new work directory SCRATCH can be used with the small manifests in evidence/.
"""
from pathlib import Path, PurePosixPath
import sys,tarfile,time,json,csv,hashlib,threading
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import urlparse
import pandas as pd
from audit import write
BASE={
'decomp':('jihuiyang/decompbench','6954437429f3cdcd75e7c977cebdf4d7d0636df0',152),
'pds':('bandham-manikanta/vllm-pd-disaggregation-study','a2c563072a546ac753f1bff79a31820cdef593c3',279)}
def check_bytes(x,v):
    assert len(x)==int(v['bytes'])
    h=hashlib.sha256(x).hexdigest()
    h1=hashlib.sha1(b'blob '+str(len(x)).encode()+b'\0'+x).hexdigest()
    if v.get('sha256'):assert v['sha256']==h
    if v.get('git_blob'):assert v['git_blob']==h1
    return h,h1

def fetch(src,out,id,download=False,discovery=None):
    repo,ref,n=BASE[id]
    manifest=Path(__file__).resolve().parents[1]/'evidence'/(id+'_files.csv') if discovery is None else Path(discovery)
    base='https://raw.githubusercontent.com/'+repo+'/'+ref+'/'
    with manifest.open(encoding='utf-8',newline='') as f:
        items={v['url'].removeprefix(base):v for v in csv.DictReader(f) if v.get('url')}
    assert n==len(items)==len({PurePosixPath(nm).name for nm in items})
    for name,v in items.items():
        assert name.startswith('results/') and name.endswith(('.json','.csv')) and v['url']==base+name
        assert '..' not in name and '\\' not in name and ':' not in name and int(v['bytes'])<8000000
    src.mkdir(exist_ok=True,parents=True)
    missing={p:v for p,v in items.items() if not (src/PurePosixPath(p).name).exists()}
    if missing and download:
        import requests
        if id=='decomp' and len(missing)>8:
            # The archive is streamed. Never extract other files from the source tree.
            try:
                with requests.get('https://codeload.github.com/'+repo+'/tar.gz/'+ref,stream=True,timeout=(10,65)) as res:
                    res.raise_for_status()
                    with tarfile.open(fileobj=res.raw,mode='r|gz') as entries:
                        for e in entries:
                            p=e.name.partition('/')[2]
                            if p not in missing or not e.isfile():continue
                            assert e.size==int(missing[p]['bytes'])
                            x=entries.extractfile(e).read();check_bytes(x,missing[p])
                            (src/PurePosixPath(p).name).write_bytes(x)
                            del missing[p]
                            if not missing:break
            except (requests.RequestException,tarfile.TarError,EOFError,OSError) as exc:
                print('archive unavailable, use pinned files',type(exc).__name__,len(missing),flush=True)
        def get_file(rec):
            p,v=rec
            for attempt in range(4):
                try:
                    response=requests.get(base+p,timeout=(10,60))
                    response.raise_for_status();x=response.content
                    check_bytes(x,v);(src/PurePosixPath(p).name).write_bytes(x);return
                except (requests.RequestException,AssertionError):
                    if attempt==3:raise
                    time.sleep(1<<attempt)
        if missing:
            with ThreadPoolExecutor(max_workers=3) as ex:list(ex.map(get_file,missing.items()))
    result=[]
    for p,v in sorted(items.items()):
        x=(src/PurePosixPath(p).name).read_bytes()
        h,h1=check_bytes(x,v)
        if p.endswith('.json'):assert isinstance(json.loads(x),dict)
        result.append(dict(url=base+p,bytes=len(x),sha256=h,git_blob=h1))
    write(result,out,id+'_files')
    print(id,len(result),'bytes',sum(x['bytes'] for x in result),flush=True)
if __name__=='__main__':fetch(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3],'--download' in sys.argv)
