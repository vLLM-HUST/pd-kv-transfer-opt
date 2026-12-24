"""Exact checkpoints for a pinned, non-speculative TP2 Qwen3.5 runner.

The replay client remembers digests of completed calls only. Each side
owns its own entries, in the existing local Mooncake pool. An attention
page is immutable once full. Conv and recurrent are saved as a unit with
the final (possibly partial) page. No token values are logged.
"""
from array import array
from hashlib import sha256
from pathlib import Path
from time import time_ns

PAGE=2048
pending={}


def tags(namespace, ids, positions):
    buf=memoryview(array('I',ids)).cast('B')
    h=sha256(namespace.encode()+b'\0')
    result={}
    prev=0
    for pos in sorted(set(positions)):
        assert 0<pos<=len(ids)
        h.update(buf[4*prev:4*pos])
        result[pos]=h.hexdigest()
        prev=pos
    return result


class History:
    """No lookahead. A request may only resume an identical processed prefix."""
    def __init__(self):
        self.saved={'P':{},'D':{}}

    def plan(self,namespace,ids,out,remote,row):
        n=len(ids)-1
        final=n+len(out)
        # The replay knows the forced continuation. Its digest labels only
        # a write after its last forward. It is never a read candidate here.
        stops=set(range(PAGE,final+1,PAGE))|{n,final}
        stops.update(b for s in self.saved.values() for b in s if b<n)
        table=tags(namespace,ids+out[:-1],stops)
        def side(role,load):
            keep=[n] if role=='P' else [n,final]
            hit=max((b for b,h in self.saved[role].items()
                     if load and b<n and table[b]==h),default=0)
            row[role+'_resume']=hit
            return dict(tg_keep=[[b,table[b]] for b in keep],
                        tg_pages=[table[i] for i in range(PAGE,keep[-1]+1,PAGE)],
                        tg_resume=hit,tg_digest=table.get(hit))
        return (side('P',True) if remote else None,side('D',not remote))

    def commit(self,p,d):
        for role,s in zip('PD',(p,d)):
            if s:self.saved[role].update(s['tg_keep'])


def buffers(pool,blocks,n,tag,pages,hbm):
    """Skip complete resident pages. Never load over a shared HBM block."""
    assert len(blocks)==4 and len(tag)==64 and all(s==PAGE for s in pool.grouped_block_size)
    assert 0<=hbm<n and hbm%PAGE==0
    last=(n-1)//PAGE
    for group in range(4):
        for i in (range(hbm//PAGE,last+1) if group==0 else [last]):
            bid=blocks[group][i]
            assert bid>0,(group,i,bid)
            addresses,sizes,actual=pool.token_database.prepare_value(
                i*PAGE,(i+1)*PAGE,blocks[group],kv_cache_group_id=group,block_id=bid)
            assert bid==actual and addresses and len(addresses)==len(sizes)
            if not group:assert sum(sizes)==20971520
            h=pages[i] if group==0 and i<n//PAGE else tag
            yield f'tg:v2:{pool.tp_rank}:{group}:{h}',addresses,sizes,group,i,bid


def audit(pool,entries):
    if not Path('audit_pages').exists():return {}
    import torch
    by_addr={t.data_ptr():t for item in pool.kv_caches.values() for t in pool._as_cache_tuple(item)}
    hashes={}
    for _,_,_,g,i,bid in entries:
        for addr in pool.group_kv_caches_base_addr[g]:
            t=by_addr[addr]
            scale=t.shape[0]//pool.num_blocks
            assert scale>=1 and scale*pool.num_blocks==t.shape[0]
            data=t[bid*scale:(bid+1)*scale].contiguous().cpu().view(torch.uint8).numpy()
            kind='kv' if not g else ('conv' if data.nbytes<100000 else 'recurrent')
            hashes.setdefault(f'{kind}/{g}/{i}',sha256()).update(data.tobytes())
    return dict(hashes={k:v.hexdigest() for k,v in hashes.items()})


def io(rid,blocks,n,tag,pages,hbm,load):
    from host_tcp import event
    import hybrid,torch
    pool=hybrid.pool
    t=time_ns()
    items=list(buffers(pool,blocks,n,tag,pages,hbm))
    assert sum(sum(e[2]) for e in items[-3:])==32194560
    torch.npu.current_stream().synchronize()
    if not load:
        # Avoid a second write of completed pages on this session.
        present=pool.m_store.exists([e[0] for e in items])
        assert len(present)==len(items)
        items=[e for e,v in zip(items,present) if v!=1]
    packed=Path('pack_state').exists() and len(items)>=4
    if items:
        if packed:
            from packed_state import prepare
            args,scatter=prepare(pool,items,load)
        else:
            args=[[e[j]for e in items] for j in range(3)]
        if load:
            rc=pool.m_store.get(*args)
            assert rc is not None and list(rc)==[0]*len(items),(rid,n,rc)
            if packed:scatter()
        else:
            pool.m_store.put(*args)
            assert list(pool.m_store.exists(args[0]))==[1]*len(items),(rid,n)
    event('session_get' if load else 'session_put',request=rid,rank=pool.tp_rank,
          begin=t,boundary=n,tag=tag,hbm=hbm,pages=max(0,len(items)-3),packed=packed,
          bytes=sum(sum(e[2]) for e in items),**audit(pool,items))


def load_meta(meta):
    pending.update(getattr(meta,'tg_save',{}))
    for rid,(blocks,n,tag,pages,hbm) in getattr(meta,'tg_load',{}).items():
        io(rid,blocks,n,tag,pages,hbm,True)


def checkpoint(runner,schedule,before):
    if not pending:return
    for rid in runner.input_batch.req_ids:
        if rid not in pending:continue
        steps,pages,at_entry=pending[rid]
        state=runner.requests[rid]
        count=schedule.num_scheduled_tokens.get(rid,0)
        if not count:continue
        done=state.num_computed_tokens
        pos=done if before else done+count
        n,tag=steps[0]
        if pos<n or (before and not at_entry):continue
        assert pos==n and before==at_entry,(rid,n,done,count,before,at_entry)
        io(rid,state.block_ids,n,tag,pages,0,False)
        steps.pop(0)
        if not steps:pending.pop(rid)
        else:pending[rid]=(steps,pages,False)


def hooks(moon,runner,sched,planner,split):
    match='        # No remote prefill for this request.\n        return 0, False'
    local="""        if params and params.get("tg_resume"):
            assert not params.get("do_remote_prefill")
            n=params["tg_resume"]
            assert 0<n<request.num_prompt_tokens and self.block_size==2048
            params.pop("tg_hbm",None)
            if n>num_computed_tokens:
                params["tg_hbm"]=num_computed_tokens
                return n-num_computed_tokens,False
"""
    alloc="""        if params is not None and (params.get("do_remote_prefill", False) or params.get("do_remote_decode", False)):
            self._reqs_in_batch.add(request.request_id)"""
    save="""        if params and params.get("tg_keep") and not params.get("tg_seen"):
            self.__dict__.setdefault("_tg_save",{})[request.request_id]=(
                params["tg_keep"],params["tg_pages"],bool(params.get("do_remote_prefill")))
            params["tg_seen"]=True
        if params and "tg_hbm" in params:
            hbm=params.pop("tg_hbm")
            assert num_external_tokens==params["tg_resume"]-hbm
            self.__dict__.setdefault("_tg_load",{})[request.request_id]=(
                blocks.get_block_ids(),params["tg_resume"],params["tg_digest"],params["tg_pages"],hbm)
"""
    meta='        meta = MooncakeConnectorMetadata()\n\n        # Loop through scheduled reqs and convert to ReqMeta.'
    use='        for req_id, meta in metadata.requests.items():\n            if meta.do_virtual:'
    pre='                    __import__("state_probe").before_forward(self,scheduler_output,preprocess_bufs)'
    post='            if _exp2.enabled:\n                _exp2.finish_forward(_exp2_forward)'
    candidate='            and request.kv_transfer_params.get("do_remote_prefill")\n            and isinstance(coordinator, HybridKVCacheCoordinator)'
    skip='        if self.kv_role == "kv_consumer" and (__import__("state_probe").mode()=="hbm"'
    end='        num_external_computed_tokens,\n    )\n\n\ncurrent_parameters'
    return [(moon,match,local+match),(moon,alloc,save+alloc),
            (moon,meta,meta+"""
        meta.tg_save=self.__dict__.pop("_tg_save",{})
        meta.tg_load=self.__dict__.pop("_tg_load",{})
        # A one-step prompt must install its save target before that very forward.
        if meta.tg_load or meta.tg_save:
            scheduler_output.has_sync_kv_loads=True"""),
            (moon,use,'        __import__("session_cache").load_meta(metadata)\n'+use),
            (planner,skip,'        if "tg_hbm" in (request.kv_transfer_params or {}):return 0,False\n'+skip),
            (sched,candidate,candidate.replace('request.kv_transfer_params.get("do_remote_prefill")',
               '(request.kv_transfer_params.get("do_remote_prefill") or request.kv_transfer_params.get("tg_resume",0)%2048)')),
            (runner,pre,pre+'\n                    __import__("session_cache").checkpoint(self,scheduler_output,True)'),
            (runner,post,post+'\n            __import__("session_cache").checkpoint(self,scheduler_output,False)'),
            (split,'    return _original_mamba_block_aligned_split(','    allowed = _original_mamba_block_aligned_split('),
            (split,end,end.replace('\n\n\ncurrent_parameters',"""
    if kv_transfer_config is not None and kv_transfer_config.is_kv_consumer and params.get("tg_keep"):
        stop = request.num_prompt_tokens - 1
        if start < stop:
            allowed = min(allowed, stop-start)
    return allowed


current_parameters"""))]
