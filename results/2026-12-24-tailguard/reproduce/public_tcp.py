"""Read Jun (2026), Chunk First. Data CC BY 4.0. Only public timing/length data.
Checks v1.0 release assets against published hashes. Never executes upstream code.
python -B public_tcp.py SCRATCH OUT               # expects local archives
python -B public_tcp.py SCRATCH OUT --download    # ~1.06 GB download
"""
from pathlib import Path,PurePosixPath
import sys,time,hashlib,tarfile,json,gzip
import numpy as np
import pandas as pd
from audit import write,sha
SLUG='sunghyunjun/pd-disaggregation-over-tcp'
COMMIT='80f2cb1064163d0440b7beff03edb77f56a5be83'
TAG='v1.0'
FILES={
'results/safe_runs.csv':(227241,'b3e6b6a7abb610dd54ad4836a3318f44f3ccbccfcfd82caed8ca7c7dc46ce3e4'),
'results/all_runs.csv':(216502,'6ed639cb0fd7f525c9415e138d1a31779a91c31fdfd7ad1e14f353b4e083a22f'),
'results/per_request.json.gz':(3142666,'d6159d33523a59b0d759a6038f488a549930fad20a89aed518608a7a0ac6da4e'),
'LICENSE':(380,'ca8ff4dd37571fa61edb09f03f67813ed50a3c463e30e4c975a791c06bf50681'),
'E7.tar.gz':(538529128,'189cf5cf9a01d99ba7ed5649ca54ad6a49a82e90f647564d48edefc22f38bf1e'),
'E8.tar.gz':(320897363,'3f3b49e6c4c8f96351131e5c736f496dc3a92354f8771da6ea3efc45cc0baf02'),
'E9.tar.gz':(191985766,'8ccb0b6a1b0b03d45ea0c593f025840e55af33194ca9708a42c35a19b2f9f63e'),
}
def url(name):
    return ('https://github.com/'+SLUG+'/releases/download/'+TAG+'/results-'+name
            if name.endswith('.tar.gz') else 'https://raw.githubusercontent.com/'+SLUG+'/'+COMMIT+'/'+name)
def verify_files(src,out,download,files=FILES,suffix=""):
    result=[]
    for name,(n,want) in files.items():
        p=src/name
        if not p.is_file() and download:
            import requests
            p.parent.mkdir(exist_ok=True,parents=True)
            temp=p.with_name(p.name+'.chunk-first.partial');step=32*1024**2
            with temp.open('wb') as f:
                for x in range(0,n,step):
                    hi=min(x+step,n)
                    for attempt in range(5):
                        try:
                            if n<=step:r=requests.get(url(name),timeout=(12,90))
                            else:
                                r=requests.get(url(name),headers={'Range':f'bytes={x}-{hi-1}'},timeout=(12,90))
                                assert r.status_code==206 and r.headers.get('Content-Range','').startswith(f'bytes {x}-{hi-1}/')
                            assert r.ok and len(r.content)==hi-x
                            f.write(r.content);break
                        except Exception:
                            if attempt==4:raise
                            time.sleep(2)
            with temp.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==want
            assert not p.exists()
            temp.rename(p)
        with p.open('rb') as f: h=hashlib.file_digest(f,'sha256').hexdigest()
        assert h==want and p.stat().st_size==n
        result.append(dict(source=name,bytes=n,sha256=want,url=url(name),author='Sunghyun Jun',license='CC BY 4.0'))
    write(result,out,'tcp_files'+suffix)

def load(src):
    safe=pd.read_csv(src/'results'/'safe_runs.csv',keep_default_na=False).set_index('run_id')
    raw=pd.read_csv(src/'results'/'all_runs.csv',keep_default_na=False).set_index('run_id')
    assert safe.index.is_unique and len(safe)==455 and raw.index.equals(safe.index)
    assert (safe[raw.columns]==raw).all().all()
    c=json.loads(gzip.decompress((src/'results'/'per_request.json.gz').read_bytes()))
    assert len(c)==327 and {k:v['safety'] for k,v in c.items()}==safe[safe.safety!='제외'].safety.to_dict()
    return safe,c

def get(src,out,stages=('E7','E8','E9'),suffix=''):
    safe,c=load(src)
    cache=src/'clean';cache.mkdir(exist_ok=True)
    rec=[];align=[]
    for stage in stages:
        sub=safe[(safe.stage==stage)&(safe.safety=='안전')]
        assert sub.prefix_caching.eq('off').all(),(stage,sub.prefix_caching.value_counts())
        todo=set(sub.index)
        print('begin',stage,len(todo),flush=True)
        with tarfile.open(src/(stage+'.tar.gz'),'r|gz') as tar:
            for ent in tar:
                # Read specific JSON records only. No tar member paths are written to disk.
                parts=PurePosixPath(ent.name).parts
                if len(parts)!=3 or not ent.isfile() or parts[-1]!='bench.json' or parts[0]!=stage:continue
                k=parts[1]
                if k not in todo:continue
                assert 1<=ent.size<300000000
                todo.remove(k)
                blob=tar.extractfile(ent).read()
                hv=hashlib.sha256(blob).hexdigest()
                v=json.loads(blob);info=c[k];meta=safe.loc[k]
                assert v['duration']==info['duration'] and v['output_lens']==info['outlen']
                assert [round(t,5) for t in v['ttfts']]==info['ttft']
                assert [round(t,4) for t in v['latencies']]==info['e2e']
                assert [round(max(a),5) if a else None for a in v['itls']]==info['maxitl']
                assert [int(bool(e)) for e in v['errors']]==info['err']
                a=np.array(v['start_times']);a=(a-a.min())*1e3
                t=np.array(v['ttfts'])*1e3;e=np.array(v['latencies'])*1e3
                y=np.array(v['output_lens'],dtype=np.int64);x=np.array(v['input_lens'],dtype=np.int64)
                ok=np.array(info['err'])==0
                n=len(ok);cnt=np.array([len(i) for i in v['itls']])
                assert n==v['num_prompts'] and v['completed']==ok.sum()
                assert v['total_output_tokens']==y[ok].sum()
                fits=cnt+1==y
                ends=np.array([sum(i) for i in v['itls']])*1e3+t-e
                mxe=abs(ends[ok]).max() if ok.any() else 0
                ofs=np.r_[0,cnt.cumsum()]
                gaps=np.concatenate(v['itls'],dtype=np.float64)*1e3
                # Release order matters in every controlled comparison. Keep no text or node identifiers.
                np.savez(cache/(k+'.npz'),start=a,ttft=t,e2e=e,ok=ok,outlen=y,inlen=x,indptr=ofs,gaps=gaps)
                row=dict(run=k,stage=stage,config=meta.config,workload=meta.workload,model=meta.model,
                   rate=meta.rate,reported_chunk=meta.chunk,network=meta.network,n=n,ok=ok.sum(),errors=(~ok).sum(),
                   input_total=x[ok].sum(),out=y[ok].sum(),duration=v['duration'],tps=v['total_output_tokens']/v['duration'],
                   last_ms=(a+e)[ok].max(),leftover_ms=v['duration']*1e3-(a+e)[ok].max(),gaps=cnt[ok].sum(),
                   events_ne_outputs=((~fits)&ok).sum(),max_abs_err_ms=mxe,
                   input_sha256=hashlib.sha256(x.astype('<i8').tobytes()).hexdigest(),
                   output_sha256=hashlib.sha256(y.astype('<i8').tobytes()).hexdigest(),sha256=hv)
                assert abs(float(meta.out_tok_per_s)-row['tps'])<1e-5
                rec.append(row)
        assert not todo,todo
        print('done',stage,len(rec),flush=True)
    z=pd.DataFrame(rec).sort_values('run')
    write(z,out,'tcp_raw_runs'+suffix)
    print(z.groupby('stage')[['n','ok','errors','out','gaps','events_ne_outputs']].sum().to_string())
    print(z.groupby('stage')[['max_abs_err_ms','leftover_ms']].agg(['min','max']).to_string())
if __name__=='__main__':
    src,dst=map(Path,sys.argv[1:3])
    verify_files(src,dst,'--download' in sys.argv)
    get(src,dst)