"""Public, optional reconstruction of token boundaries. Never saves prompts or token IDs.

python -B render_audit.py /path/to/e2cea075-repo ./output ./public-tokenizer-and-tool-configs --fetch
The default has no network. --fetch retrieves the exact public source objects in the
pinned selection and the two public tokenizer files, plus SWE-agent tool configs.
The alternative is to supply ./assets/swe-XX.traj plus the tokenizer and tool configs.
Outputs are lengths, booleans, counts and digests only. The model is not loaded.
"""
from pathlib import Path
import csv, json, sys, hashlib, gzip, argparse, time, functools, urllib.parse, os
import numpy as np

def sha(b):
    return hashlib.sha256(b).hexdigest()

def lcp(x,y):
    n=min(len(x),len(y))
    a=(x[:n]!=y[:n])
    return int(a.argmax()) if a.any() else n

def checked(path, url, expected, allow):
    if path.exists():
        b=path.read_bytes()
    elif allow:
        import requests
        for k in range(3):
            try:
                r=requests.get(url,timeout=(15,100))
                r.raise_for_status()
                b=r.content
                if sha(b)!=expected: raise ValueError('source identity')
                break
            except (requests.RequestException, ValueError):
                if k==2: raise
                time.sleep(4+k)
    else:raise FileNotFoundError(path)
    if sha(b)!=expected:raise ValueError('digest mismatch: '+path.name)
    return b

def audit_session(cfg, renderer, tools, items, spec, sid, window, assets, allow, swe, workload):
    import itertools
    tok,tpl,separable=renderer
    src=cfg['source_base']+urllib.parse.quote(spec['source_key'])
    raw=checked(assets/(sid+'.traj'),src,spec['sha256'],allow)
    source=json.loads(raw)
    size=len(raw)
    del raw
    trace=source['trajectory']
    assert len(trace)==spec['calls'] and source['info']['exit_status']=='submitted'
    @functools.lru_cache(maxsize=640)
    def enc(s):
        return np.asarray(tok.encode(s,add_special_tokens=False).ids,dtype='<u4')
    def encode(s,full=False):
        if full or not separable:return enc(s)
        return np.concatenate([enc(k) for k in swe.CHAT_BARRIERS.split(s) if k])
    stub=[{'role':'user','content':'x'}]
    stubhead=tpl.render(messages=stub,add_generation_prompt=True,enable_thinking=True)
    newline,=enc('\n')
    double,=enc('\n\n')
    allrows=[]
    hist=[]
    pairlen=[]
    previous=prior_out=bridge=alt_prev=prior_alt_out=None
    for t,step in enumerate(trace):
        m=items[(sid,t)]
        msgs=list(swe.visible_messages(step['query']))
        s=tpl.render(messages=msgs,tools=tools,add_generation_prompt=True,enable_thinking=True)
        assert s.endswith('<think>\n')
        x=encode(s)
        if t in (0,len(trace)//2,len(trace)-1):assert np.array_equal(x,enc(s))
        assert len(x)==m['prompt_tokens'] and sha(x.tobytes())==m['prompt_sha256'],(sid,t,'prompt')
        # A template-only sensitivity. This is a different input: no quality or
        # serving claims. Use the same assistant text whenever it is compatible.
        alt=tpl.render(messages=msgs,tools=tools,add_generation_prompt=True,enable_thinking=False)
        assert alt==s+'\n</think>\n\n'
        ax=encode(alt)
        l=0 if previous is None else lcp(x,previous)
        assert l==m['prefix_tokens']
        ov=(len(previous)-l) if t else None
        merge=bool(t and ov==1 and len(x)>l and previous[l]==newline and x[l]==double)
        record=dict(session=sid,turn=t,in_plan=int(window['first']<=t<window['stop_exclusive']),
                    prompt=len(x),target=m['target_tokens'],lcp=l,prior_trim=ov,
                    newline_merge=int(merge),alt_prompt=len(ax),
                    alt_lcp=(lcp(ax,alt_prev) if t else None))
        if prior_out is not None:
            fx=np.concatenate([previous,prior_out])
            assert bridge is not None
            record.update(prev_full=len(fx),lcp_with_output=lcp(fx,x),
                    canonical=len(bridge),canonical_lcp=lcp(bridge,x),
                    canonical_hit=int(lcp(bridge,x)==len(bridge)),
                    canonical_replay=len(bridge)-lcp(fx,bridge))
        if prior_alt_out is not None:
            ay=np.concatenate([alt_prev,prior_alt_out])
            record.update(alt_prev_full=len(ay),alt_plus_lcp=lcp(ay,ax),
                           alt_full_match=int(lcp(ay,ax)==len(ay)))
        if window['warmup']<=t<window['stop_exclusive']:
            lengths=[lcp(v,x) for v in hist]
            pairlen.append(dict(session=sid,turn=t,start=window['warmup'],lcp=lengths))
            if hist:
                assert lengths[-1]==l
                record.update(best_lcp=max(lengths),best_age=1+lengths[::-1].index(max(lengths)),
                              best_gain=max(lengths)-l)
            hist.append(x)
        msg=workload.assistant(source,t)
        if msg is None:
            assert m['target_tokens'] is None
            prior_out=bridge=prior_alt_out=None
        else:
            rendered=tpl.render(messages=stub+[msg],add_generation_prompt=False,enable_thinking=True)
            assert rendered.startswith(stubhead) and rendered.endswith('<|im_end|>\n')
            answer=rendered[len(stubhead):-1]
            prior_out=enc(answer)
            assert len(prior_out)==m['target_tokens'] and sha(prior_out.tobytes())==m['target_sha256'],(sid,t,'target')
            # This candidate uses only the prompt and the already completed output.
            decoded=tok.decode(prior_out.tolist(),skip_special_tokens=False)
            assert decoded==answer
            bridge=encode(s+decoded)
            prior_alt_out=enc(decoded[len(alt)-len(s):]) if (s+decoded).startswith(alt) else None
            record.update(alt_target=(len(prior_alt_out) if prior_alt_out is not None else None))
        previous=x
        alt_prev=ax
        allrows.append(record)
    enc.cache_clear()
    return allrows,pairlen,size

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('repo',type=Path)
    ap.add_argument('out',type=Path)
    ap.add_argument('assets',type=Path)
    ap.add_argument('--fetch',action='store_true')
    ap.add_argument('--sessions',nargs='*',type=int)
    args=ap.parse_args()
    repo=args.repo.resolve()
    base=repo/'tailguard-tcp-pilot-1p2d'
    sys.path[:0]=[str(repo),str(base)]
    import workload
    from pd_kv_transfer_opt.workloads import swe_pro_rdma as swe
    cfg=json.loads((repo/swe.SELECTION).read_bytes())
    out=args.out
    out.mkdir(exist_ok=True,parents=True)
    args.assets.mkdir(exist_ok=True,parents=True)
    iv={e['session']:e for e in json.loads((base/'intervals.json').read_bytes())}
    with gzip.open(base/'tokens.jsonl.gz','rt',encoding='utf-8') as f:
        items={(r['session'],r['turn']):r for r in map(json.loads,f)}
    for key,h in cfg['tokenizer_files'].items():
        p=args.assets/key
        raw=checked(p,'https://huggingface.co/Qwen/Qwen3.5-35B-A3B/resolve/main/'+key,h,args.fetch)
        if not p.exists():p.write_bytes(raw)
    renderer=swe.chat_renderer(args.assets,cfg)
    def localfetch(url,h):
        name=url.split('/')[-2]
        p=args.assets/(name+'.yaml')
        b=checked(p,url,h,args.fetch)
        if not p.exists():p.write_bytes(b)
        return b
    orig=swe.fetch
    swe.fetch=localfetch
    try:tools=swe.tool_schemas(cfg)
    finally:swe.fetch=orig
    def execute(i):
        sid='swe-%02d'%i
        started=time.monotonic()
        vals,pairs,size=audit_session(cfg,renderer,tools,items,cfg['sessions'][i],sid,iv[sid],
                                       args.assets,args.fetch,swe,workload)
        record=dict(nbytes=size,source_sha256=cfg['sessions'][i]['sha256'],session=sid,turns=len(vals),
                    checks=sum(v['target'] is not None for v in vals),data=vals,pairs=pairs)
        # Resume from validated *derived* lengths only. No source payload.
        (out/(sid+'.lengths.json')).write_text(json.dumps(record,separators=(',',':')),encoding='utf-8')
        print(sid,len(vals),size,'nl',sum(v['newline_merge'] for v in vals),'bestdiff',
              sum(v.get('best_gain',0)>0 for v in vals),round(time.monotonic()-started,2),flush=True)
    missing=[]
    for i in (args.sessions if args.sessions else range(len(cfg['sessions']))):
        try:execute(i)
        except Exception as e:
            import traceback
            last=traceback.extract_tb(e.__traceback__)[-1]
            print('ERROR',i,type(e).__name__,Path(last.filename).name,last.lineno,flush=True)
            missing.append(i)
    if missing:raise SystemExit('Unverified sessions: '+str(missing))
    if all((out/(s+'.lengths.json')).exists() for s in iv):
        merge(out,iv,cfg)
def merge(out,iv,cfg):
    data=[];pairs=[];checks=[]
    for s in sorted(iv):
        x=json.loads((out/(s+'.lengths.json')).read_bytes())
        assert x['source_sha256']==cfg['sessions'][int(s[-2:])]['sha256']
        data.extend(x.pop('data'));pairs.extend(x.pop('pairs'))
        checks.append(x)
    for name,records in [('render_boundaries',data),('render_sources',checks)]:
        keys=sorted(set().union(*(e.keys() for e in records)))
        with (out/(name+'.csv')).open('w',encoding='utf-8',newline='') as f:
            w=csv.DictWriter(f,fieldnames=keys,lineterminator='\n')
            w.writeheader();w.writerows(records)
    with gzip.GzipFile(filename=str(out/'history_lcp.jsonl.gz'),mode='wb',mtime=0) as f:
        for x in pairs:f.write((json.dumps(x,separators=(',',':'))+'\n').encode())
    print('verified',len(data),len(pairs),sum(x['checks'] for x in checks),flush=True)

if __name__=='__main__':main()
