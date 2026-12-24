"""Optional public audit of adapter features and two histories. No prompt or token IDs exported.
Uses the verified tokenizer, source identity and tool schemas shared with views.py.
"""
import sys,json,gzip,csv,functools,urllib.parse,argparse
import numpy as np
from pathlib import Path
from render_audit import checked,lcp,sha

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('repo',type=Path);ap.add_argument('out',type=Path);ap.add_argument('assets',type=Path)
    ap.add_argument('--fetch',action='store_true')
    args=ap.parse_args()
    repo=args.repo.resolve();base=repo/'tailguard-tcp-pilot-1p2d'
    sys.path.insert(0,str(repo))
    from pd_kv_transfer_opt.workloads import swe_pro_rdma as swe
    out=args.out;out.mkdir(parents=True,exist_ok=True)
    cfg=json.loads((repo/swe.SELECTION).read_bytes())
    iv={e['session']:e for e in json.loads((base/'intervals.json').read_bytes())}
    with gzip.open(base/'tokens.jsonl.gz','rt',encoding='utf-8') as fd:
        meta={(e['session'],e['turn']):e for e in map(json.loads,fd)}
    tok,tpl,sep=swe.chat_renderer(args.assets,cfg)
    swe.fetch=lambda url,h:checked(args.assets/(url.split('/')[-2]+'.yaml'),url,h,False)
    tools=swe.tool_schemas(cfg)
    raw=(args.assets/'chat_template.jinja').read_text(encoding='utf-8')
    part='if loop.index0 > ns.last_query_index'
    assert raw.count(part)==1
    closed=tpl.environment.from_string(raw.replace(part,'if false'))
    @functools.lru_cache(maxsize=640)
    def enc(s):return np.asarray(tok.encode(s,add_special_tokens=False).ids,dtype='<u4')
    def tokens(template,msgs,ap):
        text=template.render(messages=msgs,tools=tools,add_generation_prompt=ap,enable_thinking=True)
        return np.concatenate([enc(u) for u in swe.CHAT_BARRIERS.split(text) if u]) if sep else enc(text)
    records=[];keys={};chatkeys={};variants=[]
    for sid,v in sorted(iv.items()):
        spec=cfg['sessions'][int(sid.split('-')[-1])]
        url=cfg['source_base']+urllib.parse.quote(spec['source_key'])
        src=json.loads(checked(args.assets/(sid+'.traj'),url,spec['sha256'],args.fetch))
        nodes=[]
        w=v['warmup'];last=v['stop_exclusive']
        for i,st in enumerate(src['trajectory'][:last]):
            msgs=list(swe.visible_messages(st['query']))
            x=tokens(tpl,msgs,True)
            m=meta[(sid,i)]
            assert len(x)==m['prompt_tokens'] and sha(x.tobytes())==m['prompt_sha256']
            # Numeric identifiers joined by spaces exclude "User:". Any such prompt has at least
            # 1 character per id; the first 200 IDs are sufficient to identify the first 200 chars.
            lead=' '.join(str(int(u)) for u in x[:200])[:200]
            assert len(lead)==200
            user=next((msg.get('content','') for msg in msgs if msg['role']=='user'),'')
            last_msg=msgs[-1];char=len(last_msg.get('content','') or '')
            inp=char//4 if last_msg['role']=='user' else 0
            records.append(dict(session=sid,turn=i,id=sid+'-'+str(i),warmup=w,formal=int(i>w),role=last_msg['role'],
                            num_class=keys.setdefault(lead,len(keys)),chat_class=chatkeys.setdefault(user,len(chatkeys)),
                            chat_estimate=inp,content_chars=char,total=len(x)))
            # Each node here represents a legal checkpoint candidate, never an arbitrary prefix hit.
            for name,a in [('observed',x[:-1]),('closed',tokens(closed,msgs,False))]:
                lv=[lcp(b,a) for b in nodes]
                variants.append(dict(session=sid,turn=i,kind=name,n=len(a),lcp=lv))
                nodes.append(a)
        print(sid,last,len(keys),len(chatkeys),flush=True)
        enc.cache_clear()
    with (out/'prompt_features.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]),lineterminator='\n');w.writeheader();w.writerows(records)
    with gzip.GzipFile(filename=str(out/'branch_lcp.jsonl.gz'),mode='wb',mtime=0) as f:
        for item in variants:f.write((json.dumps(item,separators=(',',':'))+'\n').encode())

if __name__=='__main__':main()