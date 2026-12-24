"""Locate *structural* Qwen tool boundaries, preserve counts and positions only.
Usage: python -B action_render.py REPO OUT ASSETS SCRATCH [--fetch] [--sessions 1 2]
Like render_audit.py, this checks public objects in memory. No tools are run.
Never persists text, generated IDs, arguments or function names. Positions start at 1.
"""
import argparse,sys,hashlib,gzip,json,re,urllib.parse,collections,time
from pathlib import Path
import numpy as np
from render_audit import checked,sha
from audit import write

def render(i,args,cfg,items,iv,renderer,swe,workload):
    sid='swe-%02d'%i
    spec=cfg['sessions'][i]
    data=checked(args.assets/(sid+'.traj'),cfg['source_base']+urllib.parse.quote(spec['source_key']),spec['sha256'],args.fetch)
    src=json.loads(data);del data
    tok,tpl,sep=renderer
    stub=[{'role':'user','content':'x'}]
    def temp(ms,ap=False):
        return tpl.render(messages=ms,add_generation_prompt=ap,enable_thinking=True)
    header=temp(stub,True)
    D='\n</think>\n\n'
    start=tok.encode(D,add_special_tokens=False).ids
    entries=[]
    turns=src['trajectory']
    for t,step in enumerate(turns):
        m=items[(sid,t)]
        obj=workload.assistant(src,t)
        if obj is None:
            assert m['target_tokens'] is None
            continue
        w=iv[sid];calls=obj.get('tool_calls',[])
        a=temp(stub+[obj])
        assert a.startswith(header) and a.endswith('<|im_end|>\n')
        text=a[len(header):-1]
        g=tok.encode(text,add_special_tokens=False)
        assert len(g.ids)==m['target_tokens'] and sha(np.asarray(g.ids,dtype='<u4').tobytes())==m['target_sha256']
        assert tok.decode(g.ids,skip_special_tokens=False)==text
        # Position at which a complete character prefix can be decoded. Handle multibyte tokens.
        def pos(j):
            if not j:return 0
            z=next(k+1 for k,(l,r) in enumerate(g.offsets) if r>=j)
            while not tok.decode(g.ids[:z],skip_special_tokens=False).startswith(text[:j]):
                z+=1
                assert z<=len(g.ids)
            return z
        T=len(text)-len('<|im_end|>')
        parts=text[:T]
        txtpos=parts.find('</think>')
        assert txtpos>=0
        content=parts[txtpos+8:]
        before=parts[:txtpos]
        fields=dict(id=sid+'-'+str(t),session=sid,turn=t,output=len(g.ids),
            in_plan=int(w['first']<=t<w['stop_exclusive']), successor=int(t+1<w['stop_exclusive']),
            source_next=int(t+1<len(turns)),calls=len(calls),action=int(bool(step['action'])),
            submitted=int(str(step['action']).strip()=='submit'),reason=int(bool(before.strip())),
            newline=int(tok.decode(g.ids[:1],skip_special_tokens=False)=='\n'),
            closed_think=pos(txtpos+8),blank_tokens=len(start) if g.ids[:len(start)]==start else 0,
            first_nonblank=0,call_open=0,name_end=0,param_end=0,function_end=0,call_end=0,argument_n=0,
            prose=0,tool='none',special_end=int(tok.decode(g.ids[-1:],skip_special_tokens=False)=='<|im_end|>'),
            next_gap=(step['execution_time'] if t+1<len(turns) else None))
        if content.strip():
            j=len(parts)-len(content.lstrip())
            fields['first_nonblank']=pos(j+1)
        if calls:
            endblock='</function>\n</tool_call>'
            assert parts.endswith(endblock)
            short=obj.copy();short.pop('tool_calls')
            intro=temp(stub+[short])
            assert intro.startswith(header) and intro.endswith('<|im_end|>\n')
            intro=intro[len(header):-len('<|im_end|>\n')]
            assert parts.startswith(intro)
            start_call=parts.index('<tool_call>',len(intro))
            fields['prose']=int(bool(parts[txtpos+8:start_call].strip()))
            f=calls[0]['function']
            nat='<tool_call>\n<function='+f['name']+'>'
            assert parts.startswith(nat,start_call)
            fields['call_open']=pos(start_call+len('<tool_call>'))
            fields['name_end']=pos(start_call+len(nat))
            fields['tool']={'bash':'shell','str_replace_editor':'edit','submit':'submit'}.get(f['name'],'other')
            fields['argument_n']=sum(len(z['function']['arguments']) for z in calls)
            fields['call_end']=pos(T)
            fields['function_end']=pos(T-len('\n</tool_call>'))
            if calls[-1]['function']['arguments']:
                tag='</parameter>'
                assert parts.endswith(tag+'\n'+endblock)
                fields['param_end']=pos(T-len('\n'+endblock))
            elif len(calls)==1:
                fields['param_end']=fields['name_end']
            else:fields['param_end']=fields['function_end']
            assert 0<fields['call_open']<=fields['name_end']<=fields['param_end']<=fields['function_end']<=fields['call_end']<=len(g.ids)
        else:
            fields['prose']=int(bool(content.strip()))
        entries.append(fields)
    assert len(entries)==sum(items[(sid,j)]['target_tokens'] is not None for j in range(len(turns)))
    return entries

def main():
    p=argparse.ArgumentParser()
    for name in ['repo','out','assets','scratch']:p.add_argument(name,type=Path)
    p.add_argument('--fetch',action='store_true')
    p.add_argument('--sessions',type=int,nargs='+')
    args=p.parse_args()
    args.scratch.mkdir(exist_ok=True,parents=True)
    repo=args.repo.resolve();base=repo/'tailguard-tcp-pilot-1p2d'
    sys.path[:0]=[str(repo),str(base)]
    import workload
    from pd_kv_transfer_opt.workloads import swe_pro_rdma as swe
    cfg=json.loads((repo/swe.SELECTION).read_bytes())
    renderer=swe.chat_renderer(args.assets,cfg)
    iv={r['session']:r for r in json.loads((base/'intervals.json').read_bytes())}
    with gzip.open(base/'tokens.jsonl.gz','rt',encoding='utf-8') as f:
        items={(r['session'],r['turn']):r for r in map(json.loads,f)}
    start=time.perf_counter()
    def cache(i):return args.scratch/('swe-%02d.action.json'%i)
    h=sha(Path(__file__).read_bytes())
    for i in args.sessions or range(len(iv)):
        if cache(i).exists():
            val=json.loads(cache(i).read_bytes())
            if val['sha']==cfg['sessions'][i]['sha256'] and val['version']==h:continue
        a=render(i,args,cfg,items,iv,renderer,swe,workload)
        cache(i).write_text(json.dumps(dict(sha=cfg['sessions'][i]['sha256'],version=h,rows=a)),encoding='utf-8')
        print(i,len(a),collections.Counter(z['calls'] for z in a),sum(z['prose'] for z in a),sum(z['newline'] for z in a),round(time.perf_counter()-start,1),flush=True)
    if not all(cache(i).exists() for i in range(len(iv))):return
    v=[]
    for i in range(len(iv)):
        val=json.loads(cache(i).read_bytes())
        assert val['sha']==cfg['sessions'][i]['sha256'] and val['version']==h
        v.extend(val['rows'])
    assert len(v)==3220
    write(v,args.out,'action_boundaries')
if __name__=='__main__':main()
