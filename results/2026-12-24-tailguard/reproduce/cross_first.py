"""Check whether two SWE histories from different sessions share a full first page.
All traffic is to the public inputs pinned by the archived manifest. Only page
equivalence classes and token counts leave this program, no texts or ids.
The expected data already include a separately verified within-chain LCP.
"""
from pathlib import Path
import argparse,sys,json,functools,gzip,urllib.parse,csv,collections
import numpy as np
from render_audit import checked,sha

def main():
    p=argparse.ArgumentParser()
    p.add_argument('repo',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('assets',type=Path)
    p.add_argument('--fetch',action='store_true')
    p.add_argument('--cache',type=Path)
    a=p.parse_args();base=a.repo/'tailguard-tcp-pilot-1p2d'
    sys.path.insert(0,str(a.repo.resolve()))
    from pd_kv_transfer_opt.workloads import swe_pro_rdma as swe
    cfg=json.loads((a.repo/swe.SELECTION).read_bytes())
    tok,tpl,sep=swe.chat_renderer(a.assets,cfg)
    swe.fetch=lambda u,h:checked(a.assets/(u.split('/')[-2]+'.yaml'),u,h,False)
    tools=swe.tool_schemas(cfg)
    obs=collections.defaultdict(list)
    with gzip.open(base/'tokens.jsonl.gz','rt',encoding='utf-8') as fp:
        for e in map(json.loads,fp):
            obs[e['session']].append(e)
    def enc(u):return np.asarray(tok.encode(u,add_special_tokens=False).ids,dtype='<u4')
    def first(d):
        x=tpl.render(messages=list(swe.visible_messages(d['query'])),tools=tools,add_generation_prompt=True,enable_thinking=True)
        return np.concatenate([enc(u) for u in swe.CHAT_BARRIERS.split(x) if u]) if sep else enc(x)
    book={};groups=collections.defaultdict(set);output=[]
    for j,spec in enumerate(cfg['sessions']):
        sid=f'swe-{j:02d}'
        side=a.cache/(sid+'.json') if a.cache else None
        if side and side.is_file():
            page=json.loads(side.read_bytes())
            assert page['source']==spec['sha256']
            page=page['labels']
        else:
            url=cfg['source_base']+urllib.parse.quote(spec['source_key'])
            src=json.loads(checked(a.assets/(sid+'.traj'),url,spec['sha256'],a.fetch))
            page={}
            for i,e in enumerate(obs[sid]):
                assert i==e['turn']
                if e['prompt_tokens']>=2048 and e['prefix_tokens']<2048:
                    v=first(src['trajectory'][i]);assert sha(v.tobytes())==e['prompt_sha256']
                    page[str(i)]=sha(v[:2048].tobytes())
            del src
            if side:
                side.parent.mkdir(parents=True,exist_ok=True)
                side.write_text(json.dumps({'source':spec['sha256'],'labels':page}),'utf-8')
        current=''
        for t,e in enumerate(obs[sid]):
            if e['prefix_tokens']<2048:current=page.get(str(t),'')
            assert bool(current)==(e['prompt_tokens']>=2048)
            cls=book.setdefault(current,len(book)+1) if current else 0
            if cls:groups[cls].add(sid)
            output.append(dict(session=sid,turn=t,page_class=cls,reencoded=int(str(t) in page)))
        print(sid,len(page),len(book),flush=True)
    assert len(output)==3243
    print('spans',sorted(len(v) for v in groups.values()))
    with open(a.out/'cross_first.csv','w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(output[0]),lineterminator='\n')
        w.writeheader();w.writerows(output)
if __name__=='__main__':main()