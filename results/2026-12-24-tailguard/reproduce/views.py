"""Token-exact check of historical re-rendering. Only lengths and role classes are exported.

python -B views.py REPO WORK_DIR ASSETS --fetch [--sessions 21 23 7]
REPO must be a read-only snapshot of commit e2cea0755ac9691b946637148721cebd29e4d98d.
Use the same public tokenizer and tools as render_audit.py. --fetch only downloads
hash-checked public trajectory files in memory. No chat contents or token IDs persist.
"""
import json,sys,gzip,functools,urllib.parse,argparse,csv
from pathlib import Path
import numpy as np
from render_audit import checked,lcp,sha

def best(x,h):
    n,k=0,-1
    for j in reversed(range(len(h))):
        t=lcp(x,h[j])
        if t>n:n,k=t,j
    return n,k

def audit(sid,spec,cfg,meta,iv,render,tools,swe,assets,allow):
    url=cfg['source_base']+urllib.parse.quote(spec['source_key'])
    src=json.loads(checked(assets/(sid+'.traj'),url,spec['sha256'],allow))
    tok,tpl,sep=render
    raw=(assets/'chat_template.jinja').read_text(encoding='utf-8')
    cond='if loop.index0 > ns.last_query_index'
    assert raw.count(cond)==1
    # no above-boundary data is used. 'closed' forces every previous assistant to
    # render exactly as before a future *new* user. 'keep' is a sensitivity only.
    closed=tpl.environment.from_string(raw.replace(cond,'if false'))
    keep=tpl.environment.from_string(raw.replace(cond,'if true'))
    @functools.lru_cache(maxsize=800)
    def enc(s):
        return np.asarray(tok.encode(s,add_special_tokens=False).ids,dtype='<u4')
    def tokens(template,msgs,ap):
        text=template.render(messages=msgs,tools=tools,add_generation_prompt=ap,enable_thinking=True)
        return np.concatenate([enc(u) for u in swe.CHAT_BARRIERS.split(text) if u]) if sep else enc(text)
    hs=[];hc=[];hk=[];out=[]
    pre=None
    w=iv['warmup']
    for i,st in enumerate(src['trajectory']):
        msgs=list(swe.visible_messages(st['query']))
        x=tokens(tpl,msgs,True)
        m=meta[(sid,i)]
        assert len(x)==m['prompt_tokens'] and sha(x.tobytes())==m['prompt_sha256']
        c=tokens(closed,msgs,False)
        k=tokens(keep,msgs,True)
        e=dict(session=sid,turn=i,actual=len(x),closed_len=len(c),keep_len=len(k),
               last_role=msgs[-1]['role'],raw_calls=len(msgs),user_n=sum(a['role']=='user' for a in msgs),
               original_lcp=int(m['prefix_tokens']),gap_s=m['tool_gap_s'],
               generated_submit=int(str(st['action']).strip()=='submit'),
               prior_action_empty=int(i>0 and not src['trajectory'][i-1]['action']),
               prior_output_valid=int(i>0 and meta[(sid,i-1)]['target_tokens'] is not None),
               # Use only counts. Nonempty stored reasoning changes the meaning of the no-strip sensitivity.
               nonempty_reasoning=sum(bool(a.get('reasoning_content')) or '</think>' in a.get('content','') for a in msgs))
        if pre is not None:
            cut=next((t for t,(a,b) in enumerate(zip(pre,msgs)) if a!=b),min(len(pre),len(msgs)))
            e.update(common_messages=cut,replaces=len(pre)-cut,prev_role=pre[-1]['role'],
                     keep_lcp=lcp(k,hk[-1]),closed_lcp=lcp(c,hc[-1]),
                     user_position_changed=int(max((z for z,m0 in enumerate(pre) if m0['role']=='user'),default=-1)!=
                                                   max((z for z,m0 in enumerate(msgs) if m0['role']=='user'),default=-1)))
            assert lcp(x,hs[-1])==m['prefix_tokens']
            b,j=best(x,hs)
            e.update(all_prior_lcp=b,all_prior_turn=j,
                     all_kept_lcp=best(k,hk)[0],two_prior_lcp=best(x,hs[-2:])[0],
                     all_alt_lcp=best(x,hc+hk)[0])
        if w<=i<iv['stop_exclusive']:
            if i>w:
                b,z=best(x,hs[w:])
                bc,u=best(x,hc[w:])
                bk,v=best(x,hk[w:])
                # Exact endpoints only, as well as 2048-aligned earlier state when available.
                def legal(t,hist,deduct,cap):
                    result=0
                    for a in hist:
                        H=min(lcp(t,a),len(a)-deduct,cap)
                        result=max(result,H//2048*2048)
                        if H>=len(a)-deduct:result=max(result,len(a)-deduct)
                    return result
                actual=legal(x,hs[w:],1,len(x)-1)
                folded=legal(x,hc[w:],0,len(x)-1)
                e.update(warm_lcp=b,warm_turn=w+z,shadow_lcp=bc,shadow_turn=w+u,
                         open_lcp=bk,open_turn=w+v,standard_legal=actual,
                         all_prior_legal=legal(x,hs,1,len(x)-1),
                         shadow_legal=folded,open_legal=legal(x,hk[w:],1,len(x)-1),
                         keep_best=best(k,hk[w:])[0])
            # Extra shadow work at this request, after the actual input has been processed.
            cb=best(c,hs[w:]+hc[w:]+[x])[0]
            e.update(shadow_needed=len(c)-cb)
        hs.append(x);hc.append(c);hk.append(k);pre=msgs;out.append(e)
    enc.cache_clear()
    return out

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('repo',type=Path);ap.add_argument('out',type=Path);ap.add_argument('assets',type=Path)
    ap.add_argument('--fetch',action='store_true')
    ap.add_argument('--sessions',nargs='*',type=int)
    ap.add_argument('--merge',action='store_true')
    args=ap.parse_args()
    repo=args.repo.resolve();base=repo/'tailguard-tcp-pilot-1p2d'
    sys.path.insert(0,str(repo))
    from pd_kv_transfer_opt.workloads import swe_pro_rdma as swe
    out=args.out;out.mkdir(parents=True,exist_ok=True)
    cfg=json.loads((repo/swe.SELECTION).read_bytes())
    iv={e['session']:e for e in json.loads((base/'intervals.json').read_bytes())}
    if not args.merge:
        with gzip.open(base/'tokens.jsonl.gz','rt',encoding='utf-8') as fd:
            meta={(e['session'],e['turn']):e for e in map(json.loads,fd)}
        render=swe.chat_renderer(args.assets,cfg)
        swe.fetch=lambda url,h:checked(args.assets/(url.split('/')[-2]+'.yaml'),url,h,False)
        tools=swe.tool_schemas(cfg)
        for i in args.sessions or range(32):
            s='swe-%02d'%i
            try:
                r=audit(s,cfg['sessions'][i],cfg,meta,iv[s],render,tools,swe,args.assets,args.fetch)
                (out/(s+'.views.json')).write_text(json.dumps(r,separators=(',',':')),encoding='utf-8')
                print(s,len(r),sum(e.get('all_prior_lcp',0)>e.get('warm_lcp',1000000) for e in r),
                      sum(e.get('shadow_lcp',0)>e.get('warm_lcp',1000000) for e in r),flush=True)
            except Exception as ex:
                import traceback
                print('FAIL',i,type(ex).__name__,traceback.extract_tb(ex.__traceback__)[-1].lineno,flush=True)
    missing=[s for s in iv if not (out/(s+'.views.json')).exists()]
    if missing:
        if args.sessions is None or args.merge:raise SystemExit('Unverified sessions '+str(missing))
        return
    a=[e for s in sorted(iv) for e in json.loads((out/(s+'.views.json')).read_bytes())]
    assert len(a)==cfg['calls']
    keys=sorted(set().union(*(e.keys() for e in a)))
    with (out/'views.csv').open('w',encoding='utf-8',newline='') as g:
        w=csv.DictWriter(g,fieldnames=keys,lineterminator='\n')
        w.writeheader();w.writerows(a)
    print('merged',len(a))

if __name__=='__main__':main()
