"""Coalesce the tail's individual layer buffers for a local Mooncake operation.

Preserve the store, keys, payload layout, model block count and all routing.
Each rank reuses one registered staging slab. Complete historical KV pages
that precede the tail are left on the native multi-buffer path.
"""
import torch

scratch=None
views=None
SIZE=53166080


def setup(pool):
    global scratch,views
    if scratch is None:
        scratch=torch.empty(SIZE,dtype=torch.uint8,device='npu')
        pool.m_store.register_buffer([scratch.data_ptr()],[SIZE])
        views={}
        for item in pool.kv_caches.values():
            for t in pool._as_cache_tuple(item):
                scale,rem=divmod(t.shape[0],pool.num_blocks)
                assert scale and not rem
                views[t.data_ptr()]=(t,scale)


def prepare(pool,items,loading):
    """Return Store ABI plus a completion hook. All work on the current stream."""
    setup(pool)
    keys=[];addresses=[];sizes=[]
    parts=[]
    offset=0
    for index,(key,addrs,lens,g,i,bid) in enumerate(items):
        keys.append(key)
        if index<len(items)-4:
            assert g==0
            addresses.append(addrs)
            sizes.append(lens)
            continue
        addresses.append([scratch.data_ptr()+offset])
        sizes.append([sum(lens)])
        current={}
        for addr in pool.group_kv_caches_base_addr[g]:
            t,scale=views[addr]
            part=t[bid*scale:(bid+1)*scale]
            current[part.data_ptr()]=part
        assert len(current)==len(addrs)==len(lens)
        for addr,length in zip(addrs,lens):
            src=current[addr]
            assert src.numel()*src.element_size()==length
            temp=scratch[offset:offset+length].view(src.dtype).view_as(src)
            parts.append((src,temp))
            offset+=length
    assert offset==SIZE
    if not loading:
        for dst,tmp in parts:tmp.copy_(dst,non_blocking=True)
    torch.npu.current_stream().synchronize()
    def scatter():
        for dst,tmp in parts:dst.copy_(tmp,non_blocking=True)
        # Ensure the slab can be reused by a second GET in this batch.
        torch.npu.current_stream().synchronize()
    return (keys,addresses,sizes),scatter
