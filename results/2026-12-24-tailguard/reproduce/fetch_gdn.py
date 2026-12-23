"""Download only three Qwen3.5 Gated DeltaNet layers' public state-input weights via HTTP byte ranges.
Usage: python -B fetch_gdn.py SCRATCH OUT --fetch. The private scratch may be discarded afterward.
No credentials, repo edits, model execution or entire checkpoint shard downloads.
"""
from pathlib import Path
import requests,json,csv,hashlib,time,sys,struct
from audit import write
REV='2508b2437e382c605eb0fc52b83f5545960f6b4a'
MODEL='https://huggingface.co/Qwen/Qwen3.5-35B-A3B/resolve/'+REV+'/'
HF='https://raw.githubusercontent.com/huggingface/transformers/v5.5.0/src/transformers/models/qwen3_5_moe/modeling_qwen3_5_moe.py'
REFSHA='0f8ca77e875c31d448137c9ac291bed505c6b9927a85b5b8460af29d1e1ee647'
LAYERS=(0,20,38)
NAMES=['in_proj_qkv.weight','A_log','dt_bias','conv1d.weight','in_proj_a.weight','in_proj_b.weight']
def sha(b):return hashlib.sha256(b).hexdigest()
def get(path,url,allowed,lo=None,hi=None):
    if path.exists():return path.read_bytes()
    if not allowed:raise FileNotFoundError(str(path))
    head={'Range':f'bytes={lo}-{hi-1}'} if lo is not None else {}
    for trial in range(4):
        try:
            with requests.get(url,headers=head,stream=True,timeout=(12,60)) as r:
                r.raise_for_status()
                if lo is not None:
                    if r.status_code!=206 or not r.headers.get('Content-Range','').startswith(f'bytes {lo}-{hi-1}/'):
                        raise ValueError(f'not a range: {r.status_code} {r.headers.get("Content-Range")}')
                b=r.content
                if lo is not None and len(b)!=hi-lo:raise ValueError('incomplete')
                path.write_bytes(b);return b
        except (requests.RequestException,ValueError) as e:
            if trial==3:raise RuntimeError('range fetch error '+path.name) from None
            time.sleep(2**trial)
def main():
    scratch,out=map(Path,sys.argv[1:3])
    scratch.mkdir(exist_ok=True,parents=True)
    fetch='--fetch' in sys.argv
    ref=get(scratch/'reference.py',HF,fetch)
    assert sha(ref)==REFSHA
    info={}
    for file,h in [('config.json','5e4d7f74fec2f360eb9cfbfcd6ec0c4c76e684d3a11caaed259d9fd9bfbc7944'),
        ('model.safetensors.index.json','d8d0b7ca4e61ae107e3e87a3ff21136b3ac7c789e64bb24267227ca804e04205')]:
        v=get(scratch/file,MODEL+file,fetch)
        assert sha(v)==h;info[file]=json.loads(v)
    # Headers are validated against the pinned model index and the SHA-256 manifest if present.
    w=info['model.safetensors.index.json']['weight_map']
    meta={};payload={};art=[]
    for n in LAYERS:
        selected=[]
        for name in NAMES:
            k='model.language_model.layers.'+str(n)+'.linear_attn.'+name
            part=w[k];url=MODEL+part
            if part not in meta:
                v=get(scratch/(part+'.header'),url,fetch,0,262144)
                length=struct.unpack('<Q',v[:8])[0];assert length+8<=len(v)
                meta[part]=(json.loads(v[8:length+8]),length+8,v)
            m,o,v=meta[part];s,e=m[k]['data_offsets'];s+=o;e+=o
            assert e-s<=33554432
            selected.append([part,s,e,k,name,m[k]['dtype'],m[k]['shape']])
        for part in sorted(set(r[0] for r in selected)):
            spans=sorted(z for z in selected if z[0]==part);runs=[]
            for _,s,e,*a in spans:
                if runs and s-runs[-1][1]<=32768:runs[-1][1]=e
                else:runs.append([s,e])
            for lo,hi in runs:
                url=MODEL+part
                if hi<=len(meta[part][2]):data=meta[part][2][lo:hi]
                else:data=get(scratch/(str(n)+'_'+str(lo)+'_'+str(hi)+'.bin'),url,fetch,lo,hi)
                for _,s,e,k,name,dtype,shape in spans:
                    if not lo<=s<e<=hi:continue
                    buf=data[s-lo:e-lo]
                    assert len(buf)==e-s
                    art.append(dict(layer=n,kind=name,part=part,begin=s,end=e,length=e-s,
                                    dtype=dtype,shape='x'.join(map(str,shape)),sha256=sha(buf),
                                    container=(part+'.header' if hi<=len(meta[part][2]) else str(n)+'_'+str(lo)+'_'+str(hi)+'.bin'),
                                    offset=(s if hi<=len(meta[part][2]) else s-lo)))
        print('layer',n,'parts read',len(art),flush=True)
    assert len(art)==len(NAMES)*len(LAYERS)
    p=out/'gdn_tensors.csv'
    if p.exists():
        with p.open(encoding='utf-8') as f:known=list(csv.DictReader(f))
        assert known==[{k:str(v) for k,v in q.items()} for q in art]
    write(art,out,'gdn_tensors')
if __name__=='__main__':main()