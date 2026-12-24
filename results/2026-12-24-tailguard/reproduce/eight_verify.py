"""Second, optional check. Re-render *all* prompts and compare every pair of historical inputs.
Reads only pinned public data, never saves a prompt, token ID, text fragment or new source hash.
python -B eight_verify.py SNAPSHOT OUT ASSETS [--fetch]
Requires assets from render_audit.py. SNAPSHOT is the repository root.
"""
from pathlib import Path
import numpy as np
import sys,json,hashlib,functools,urllib.parse,time
from render_audit import checked,lcp
from audit import rows,write,PAGE
import pandas as pd

def main():
    repo,out,assets=map(Path,sys.argv[1:4])
    repo=repo.resolve()
    sys.path.insert(0,str(repo))
    from pd_kv_transfer_opt.workloads import swe_pro_rdma as swe
    meta=pd.DataFrame(rows(repo/'tailguard-tcp-pilot-1p2d/tokens.jsonl.gz'))
    before=pd.read_csv(out/'views.csv')
    cfg=json.loads((repo/swe.SELECTION).read_bytes())
    render=swe.chat_renderer(assets,cfg);tok,tpl,sep=render
    swe.fetch=lambda url,h:checked(assets/(url.split('/')[-2]+'.yaml'),url,h,False)
    tools=swe.tool_schemas(cfg)
    pages={};stats=[]
    for ii,spec in enumerate(cfg['sessions']):
        s='swe-%02d'%ii
        src=json.loads(checked(assets/(s+'.traj'),cfg['source_base']+urllib.parse.quote(spec['source_key']),
                           spec['sha256'],'--fetch' in sys.argv))
        g=meta[meta.session.eq(s)].merge(before[before.session.eq(s)],on=['session','turn'],validate='1:1')
        @functools.lru_cache(maxsize=660)
        def enc(u):
            return np.array(tok.encode(u,add_special_tokens=False).ids,dtype='<u4')
        hist=[];pairs=0;cross=0;reads=0
        n=len(g);c=np.zeros((n,n),dtype='int32');work=0
        assert n==len(src['trajectory'])==spec['calls']
        for i,r in enumerate(g.itertuples()):
            assert i==r.turn
            cur=src['trajectory'][i]
            ms=list(swe.visible_messages(cur['query']))
            t=tpl.render(messages=ms,tools=tools,add_generation_prompt=True,enable_thinking=True)
            x=np.concatenate([enc(u) for u in swe.CHAT_BARRIERS.split(t) if u]) if sep else enc(t)
            assert len(x)==r.prompt_tokens and hashlib.sha256(x.tobytes()).hexdigest()==r.prompt_sha256
            assert r.user_n==sum(a['role']=='user' for a in ms)
            if i:
                k=int(r.all_prior_turn)
                c[i,:i]=np.minimum(c[k,:i],int(r.all_prior_lcp));c[:i,i]=c[i,:i]
                y=[lcp(x,h) for h in hist]
                assert np.array_equal(c[i,:i],y)
                pairs+=len(y)
                # An exact endpoint can never fall *after* the requested W. When W is
                # shorter than an endpoint, one must stop at a complete checkpoint.
                legal=max(q if q==len(h)-1 else q//PAGE*PAGE for h,z in zip(hist,y)
                          for q in [min(z,len(h)-1,len(x)-1)])
                work+=len(x)-1-legal
            else:work+=len(x)-1
            if len(x)-1>=PAGE:
                key=hashlib.sha256(x[:PAGE].tobytes()).digest()
                pages.setdefault(key,set()).add(s)
                reads+=1
                if len(pages[key])>1:cross+=1
            c[i,i]=len(x);hist.append(x)
        enc.cache_clear()
        stats.append(dict(session=s,n=n,pairs=pairs,work=work,full_first=reads,prior_other_session=cross))
        print(s,n,pairs,work,cross,flush=True)
        del hist,src
    z=pd.DataFrame(stats);print(z.sum(numeric_only=True),flush=True)
    multi=sum(len(v)>1 for v in pages.values())
    print('distinct first 2048 prefixes',len(pages),'cross session',multi,flush=True)
    assert z.work.sum()==5955992 and z.n.sum()==3243
    write(stats,out,'eight_verified')
if __name__=='__main__':main()