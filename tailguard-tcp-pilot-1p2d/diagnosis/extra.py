"""Trace the first Attention key without logging it, plus per-peer send spans."""
from pathlib import Path
from patch import change

base=Path("packages")
core=base/"vllm/v1/core"
change(core/"block_pool.py",[
    ("        if block.block_hash == block_hash_with_group_id:",
     """        __import__('block_diag').inserted.add(block_hash_with_group_id)
        if block.block_hash == block_hash_with_group_id:"""),
    ("        evicted_hashes = self._remove_cached_block_hashes(block)",
     """        if block.block_hash is not None:
            __import__('block_diag').evicted.add(block.block_hash)
        evicted_hashes = self._remove_cached_block_hashes(block)""")])
change(Path("block_diag.py"),[
    ("seen = set()", "seen = set()\ninserted = set()\nevicted = set()"),
    ('    event("apc", request=r.request_id, hits=list(hits), selected=local,',
     '''    from vllm.v1.core.block_pool import resolve_block_hashes, make_block_hash_with_group_id
    scale=m.coordinator.single_type_managers[0].block_size
    h=resolve_block_hashes(r.block_hashes,m.block_pool.hash_block_size,scale)
    first="short"
    if len(h):
        key=make_block_hash_with_group_id(h[0],0)
        first=("present" if m.block_pool.get_cached_block(h[0],[0]) else
               "evicted" if key in evicted else "removed" if key in inserted else "unseen")
    event("apc", request=r.request_id, hits=list(hits), selected=local,first=first,''')])
change(base/"vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake_connector.py",[
    ("grant(computed_block_ids)", "grant(computed_block_ids,request.request_id)")])
change(Path("host_tcp.py"),[
    ("def grant(blocks):","def grant(blocks,rid):"),
    ("json.dump([time.monotonic(),blocks],out)","json.dump([time.monotonic(),blocks,rid],out)"),
    ("created,blocks = json.load(f)","created,blocks,rid = json.load(f)"),
    ('event("sent",send_start=', 'event("sent",request=rid,send_start=')])
