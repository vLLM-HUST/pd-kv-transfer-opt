"""Read-only probes inside the engine core. Physical IDs are local to a TP rank."""
from time import time_ns
from host_tcp import event

held = {}
seen = set()
begin = 0
query = 0
reject = None
reason = ""
layout = False


def enter():
    global begin, query, reject, reason
    begin, query, reject, reason = time_ns(), 0, None, ""


def apc(m, r, local):
    global layout
    if r.request_id in seen:
        return
    seen.add(r.request_id)
    cfg = m.kv_cache_config
    if not layout:
        event("layout", blocks=cfg.num_blocks, sizes=[t.size for t in cfg.kv_cache_tensors],
              groups=[type(g.kv_cache_spec).__name__ for g in cfg.kv_cache_groups],
              chunks=[s.block_size for s in m.coordinator.single_type_managers])
        layout = True
    _, hits = m.coordinator.find_longest_cache_hit_per_group(r.block_hashes, r.num_tokens-1)
    event("apc", request=r.request_id, hits=list(hits), selected=local,
          enabled=m.enable_caching, skip=r.skip_reading_prefix_cache, hashes=len(r.block_hashes))


def fail(m, r, mode, required, watermark, reserved):
    global reject
    reject = [r.request_id, mode, required, m.block_pool.get_num_free_blocks(), watermark, reserved]


def snapshot(m):
    blocks=m.block_pool.blocks
    ids=set().union(*held.values())
    free=m.block_pool.get_num_free_blocks()
    return dict(free=free, evictable=sum(b.ref_cnt==0 and b.block_hash is not None
                and not b.is_null for b in blocks), pinned=len(ids),
                exclusive=sum(blocks[i].ref_cnt==1 for i in ids), owners=len(held))


def finish(m, r, delay):
    groups=m.get_blocks(r.request_id).blocks
    ids={b.block_id for group in groups for b in group if not b.is_null}
    if delay:
        held[r.request_id]=ids
    event("prefill_end",request=r.request_id,delayed=delay,ids=sorted(ids),
          hashed=[sum(not b.is_null and b.block_hash is not None for b in g) for g in groups],
          **snapshot(m))


def released(m, r):
    ids=held.pop(r.request_id,None)
    if ids is not None:
        event("release",request=r.request_id,returned=sum(m.block_pool.blocks[i].ref_cnt==0 for i in ids),
              **snapshot(m))


def leave(s, budget, scheduled, preempted):
    waiting=len(s.waiting)+len(s.skipped_waiting)
    why=reason or ("preempt" if preempted else "budget" if budget<=0 else "other")
    if not waiting and not scheduled:
        return
    event("tick",begin=begin,query=query,why=why if waiting else "empty",
          denial=reject, waiting_n=waiting, running_n=len(s.running), work=sum(scheduled.values()),
          **snapshot(s.kv_cache_manager))


def restore(worker, metadata, fn):
    start=time_ns()
    try:
        return fn(metadata)
    finally:
        event("store_load",rank=worker.tp_rank,begin=start)
