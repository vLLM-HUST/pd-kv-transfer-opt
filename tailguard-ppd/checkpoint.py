"""Keep the received h(N-1) in the existing D-side Mooncake pool.

The handoff and the first decode consume the same last physical page. Save
a private copy *before* that page is overwritten. Each key is scoped to one
replay, session, exact token prefix, cache group and rank. A missing full
attention page disables the optimization. Never claim a successful GET on
a missing state. Experimental path for the pinned, non-speculative engine.
"""
from hashlib import sha256
from time import time_ns
from pathlib import Path
from array import array

PAGE=2048
targets={}
def key(namespace,ids,n):
    h=sha256(namespace.encode()+b'\0')
    h.update(array('I',ids[:n]).tobytes())
    return h.hexdigest()


def plan(namespace,ids,context,last,keep):
    opts={}
    end=len(ids)-1
    if keep and end>0 and end%PAGE:
        opts.update(keep_end=end,keep_digest=key(namespace,ids,end))
    if last and last%PAGE and last<=context and last<end:
        opts.update(resume_end=last,resume_digest=key(namespace,ids,last))
    return opts


def arrays(pool,pages,n,tag):
    assert len(tag)==64 and tag.isalnum() and n>0 and n%PAGE and len(pages)==4
    assert all(step==PAGE for step in pool.grouped_block_size)
    low=n//PAGE*PAGE
    keys=[];addresses=[];sizes=[]
    for g,blocks in enumerate(pages):
        index=low//PAGE
        bid=blocks[index]
        assert bid>0,(g,index,bid)
        a,s,k=pool.token_database.prepare_value(low,low+PAGE,blocks,kv_cache_group_id=g,block_id=bid)
        assert k==bid and a and len(a)==len(s)
        # The full final physical page has the layout expected by the runner.
        # The logical resume count remains n. No bytes after n are consumed.
        keys.append(f'tg:exact:{tag}:{n}:{pool.tp_rank}:{g}')
        addresses.append(a);sizes.append(s)
    assert sum(sizes[0])==20971520
    assert sum(map(sum,sizes[1:]))==32194560
    return keys,addresses,sizes


def hashes(pool,groups,n):
    if not Path('audit_pages').is_file():return {}
    import torch
    from state_probe import page
    torch.npu.synchronize()
    by_addr={t.data_ptr():t for item in pool.kv_caches.values() for t in pool._as_cache_tuple(item)}
    return dict(digests=[page(pool,g,bs[n//PAGE],by_addr)for g,bs in enumerate(groups)])


def save(runner,schedule):
    if not targets:return
    import torch,hybrid
    from host_tcp import event
    pool=hybrid.pool
    for rid in runner.input_batch.req_ids:
        if rid not in targets:continue
        state=runner.requests[rid]
        n,tag=targets[rid]
        done=state.num_computed_tokens
        count=schedule.num_scheduled_tokens.get(rid,0)
        if not count or done<n:continue
        assert n==len(state.prompt_token_ids)-1==done and count==1
        targets.pop(rid)
        t=time_ns()
        groups=state.block_ids
        keys,addrs,sizes=arrays(pool,groups,n,tag)
        torch.npu.synchronize()
        pool.m_store.put(keys,addrs,sizes)
        assert list(pool.m_store.exists(keys))==[1]*4
        event("end_saved",request=rid,rank=pool.tp_rank,begin=t,
              boundary=n,bytes=sum(map(sum,sizes)),**hashes(pool,groups,n))


def resume(worker,rid,info):
    import torch,hybrid
    from host_tcp import event
    t=time_ns()
    pool=hybrid.pool
    blocks,full,n,tag=info
    keys,addrs,sizes=arrays(pool,full,n,tag)
    assert list(map(len,blocks))==[1,1,1,1],list(map(len,blocks))
    assert [g[0]for g in blocks]==[g[n//PAGE]for g in full]
    assert worker.tp_rank==pool.tp_rank
    codes=pool.m_store.get(keys,addrs,sizes)
    assert codes is not None and list(codes)==[0]*4
    torch.npu.synchronize()
    event("end_loaded",request=rid,rank=pool.tp_rank,begin=t,
          boundary=n,bytes=sum(map(sum,sizes)),**hashes(pool,full,n))


def hooks(moon,runner,sched,planner):
    match='        if params is not None and params.get("do_remote_prefill"):'
    original=match+'\n            # Remote prefill: get all prompt blocks from remote.'
    before="""        if params is not None and params.get("resume_end"):
            end = params["resume_end"]
            assert not params.get("do_remote_prefill")
            assert 0 < end < request.num_prompt_tokens - 1 and end % 2048
            assert self.block_size == 2048 and self.need_truncate
            if num_computed_tokens == (end // 2048) * 2048:
                params["local_tail"] = True
                return end - num_computed_tokens, True
            params.pop("local_tail", None)
"""
    alloc="""        if params is not None and (params.get("do_remote_prefill", False) or params.get("do_remote_decode", False)):
            self._reqs_in_batch.add(request.request_id)"""
    hold="""        if params and params.get("keep_end") and not params.get("keep_seen"):
            self.__dict__.setdefault("_to_preserve", {})[request.request_id] = (
                params["keep_end"],params["keep_digest"])
            params["keep_seen"] = True
        if params and params.pop("local_tail", False):
            assert num_external_tokens == params["resume_end"] % 2048
            self._reqs_in_batch.add(request.request_id)
            self.__dict__.setdefault("_to_recover", {})[request.request_id] = (
                blocks.get_unhashed_block_ids_all_groups(),blocks.get_block_ids(),
                params["resume_end"],params["resume_digest"])
            return
"""
    meta='        meta = MooncakeConnectorMetadata()\n\n        # Loop through scheduled reqs and convert to ReqMeta.'
    use='        for req_id, meta in metadata.requests.items():\n            if meta.do_virtual:'
    preface="""        import checkpoint
        checkpoint.targets.update(getattr(metadata, "to_preserve", {}))
        for req_id, info in getattr(metadata, "to_recover", {}).items():
            assert req_id in metadata.reqs_in_batch
            checkpoint.resume(self, req_id, info)
            self.kv_recv_thread.task_tracker.update_done_task_count(req_id)
"""
    call='                    __import__("state_probe").before_forward(self,scheduler_output,preprocess_bufs)'
    lookup='            and request.kv_transfer_params.get("do_remote_prefill")\n            and isinstance(coordinator, HybridKVCacheCoordinator)'
    skip='or (request.kv_transfer_params or {}).get("do_remote_prefill")):'
    return [(moon,original,before+original),
            (sched,lookup,lookup.replace('request.kv_transfer_params.get("do_remote_prefill")',
             '(request.kv_transfer_params.get("do_remote_prefill") or request.kv_transfer_params.get("resume_end"))')),
            (planner,skip,'or (request.kv_transfer_params or {}).get("local_tail") '+skip),
            (moon,alloc,hold+alloc),
            (moon,meta,meta+"""
        meta.to_preserve = self.__dict__.pop("_to_preserve", {})
        meta.to_recover = self.__dict__.pop("_to_recover", {})"""),
            (moon,use,preface+use),
            (runner,call,call+'\n                    __import__("checkpoint").save(self,scheduler_output)')]
