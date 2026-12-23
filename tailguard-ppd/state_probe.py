"""Read-only hashes in isolated cache validation. No tensors leave the worker."""
from pathlib import Path
import hashlib

FLAG=Path('audit_pages')
MODE=Path('d_store_policy')


def mode():
    s=MODE.read_text().strip() if MODE.is_file() else 'native'
    assert s in ('native','hbm','fence','serial','manual','roundtrip','short')
    return s


def observe(w,req,phase,used=None):
    if not FLAG.exists():
        return
    import torch
    from host_tcp import event
    torch.npu.synchronize()
    by_addr={t.data_ptr():t for item in w.kv_caches.values() for t in w._as_cache_tuple(item)}
    meta=req.load_spec
    through=(meta.kvpool_cached_tokens if phase=='read' else req.token_len_chunk)
    if through<=0 or through%2048:return
    end=through//2048
    # Full hashes, not sampled scalar values. Check two last attention blocks
    # and the endpoint in each recurrent group. No device address is recorded.
    for gid,ids in enumerate(req.block_ids_by_group):
        addrs=w.group_kv_caches_base_addr[gid]
        assert w.grouped_block_size[gid]==2048
        for j in (range(max(0,end-2),end) if gid==0 else [end-1]):
            bid=ids[j] if len(ids)>j else -1
            h=hashlib.sha256()
            size=0
            if bid>0:
                for addr in addrs:
                    t=by_addr[addr]
                    scale=t.shape[0]//w.num_blocks
                    assert scale>=1 and scale*w.num_blocks==t.shape[0]
                    x=t[bid*scale:(bid+1)*scale].contiguous().cpu().view(torch.uint8).numpy()
                    h.update(x.tobytes())
                    size+=x.nbytes
            event('state_page',request=req.req_id,phase=phase,rank=w.tp_rank,group=gid,
                  boundary=(j+1)*2048,block=bid,bytes=size,digest=h.hexdigest() if size else None,
                  read=bid in used if used is not None else None)


def read(w,request,keys,addrs,sizes,blocks):
    how=mode()
    if how in ('fence','serial'):
        import torch
        torch.npu.synchronize()
    if how=='serial':
        codes=[]
        for k,a,s in zip(keys,addrs,sizes):
            ret=w.m_store.get([k],[a],[s])
            assert ret is not None and len(ret)==1
            codes.append(ret[0])
    else:
        codes=w.m_store.get(keys,addrs,sizes)
    if how in ('fence','serial'):
        torch.npu.synchronize()
    observe(w,request,'read',blocks)
    if FLAG.is_file():
        from host_tcp import event
        event('state_get',request=request.req_id,rank=w.tp_rank,method=how,
              count=len(keys),bytes=sum(map(sum,sizes)),
              failures=sum(x!=0 for x in codes) if codes is not None else -1)
    return codes


def page(pool,gid,bid,by_addr,clone_from=None):
    import torch
    h=hashlib.sha256()
    if not bid or bid<0:return None
    for addr in pool.group_kv_caches_base_addr[gid]:
        t=by_addr[addr]
        scale=t.shape[0]//pool.num_blocks
        assert scale>=1 and scale*pool.num_blocks==t.shape[0]
        y=t[bid*scale:(bid+1)*scale]
        if clone_from is not None:
            assert clone_from>0
            y.copy_(t[clone_from*scale:(clone_from+1)*scale])
        h.update(y.contiguous().cpu().view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def before_forward(runner,schedule,buf):
    import hybrid
    if not FLAG.is_file():return
    import torch
    from host_tcp import event
    pool=hybrid.pool
    torch.npu.synchronize()
    by_addr={t.data_ptr():t for item in pool.kv_caches.values() for t in pool._as_cache_tuple(item)}
    for i in runner.input_batch.req_ids:
        state=runner.requests[i]
        if schedule.num_scheduled_tokens.get(i,0)<2:continue
        done=state.num_computed_tokens
        n=schedule.num_scheduled_tokens[i]
        groups=state.block_ids
        if not groups or done==0:continue
        src=(done-1)//2048
        dst=(done+n-1)//2048
        is_last=done+n>=len(state.prompt_token_ids)
        if not is_last and done!=77824:continue
        part=[page(pool,0,b,by_addr) for b in groups[0][:src+1]]
        a=[groups[g][src] for g in (1,2,3)]
        b=[groups[g][dst] for g in (1,2,3)]
        old=[page(pool,g,z,by_addr) for g,z in enumerate(a,1)]
        new=[page(pool,g,z,by_addr) for g,z in enumerate(b,1)]
        method=mode()
        if method=='manual' and src!=dst and done%2048==0 and all(a) and all(b):
            for g,bb in enumerate(b,1):
                if a[g-1]!=bb:page(pool,g,bb,by_addr,a[g-1])
        event('forward_state',request=i,rank=pool.tp_rank,done=done,n=n,
              src=a,dst=b,history=part,previous=old,current=new,method=method,copy_n=int(buf.offset))
