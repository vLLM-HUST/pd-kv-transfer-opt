"""TP2/EP2, no CP/PP. Keep native allocation, peer selection and completion."""
import os
import time
from host_tcp import event, grant, serve, pull

pool = None
plans = {}


def register_pool(obj):
    global pool
    pool = obj


def attach(worker):
    worker._is_mamba_group = [
        type(group.kv_cache_spec).__name__ == "MambaSpec"
        for group in worker.kv_cache_config.kv_cache_groups]
    if not any(worker._is_mamba_group) or all(worker._is_mamba_group):
        raise RuntimeError("expected hybrid KV cache groups")
    if os.environ["PILOT_INSTANCE"].startswith("P"):
        serve(worker)


def enqueue(worker, rid, meta):
    if meta.remote_ptp_size != 2 or worker.tp_size != 2:
        raise RuntimeError("unexpected TP")
    plans[rid] = worker,meta,time.time_ns()
    event("queued",request=rid,rank=worker.tp_rank,hbm_tokens=meta.num_computed_tokens,
          logical_missing=list(map(len,meta.local_block_ids)))


def restore(meta, state):
    # Native Store key generation and destination address mapping. Only complete
    # pages qualify. An intermediate recurrent checkpoint cannot replace h(N-1).
    db = pool.token_database
    keys, addresses, sizes, blocks = [], [], [], []
    for g,ids in enumerate(meta.local_full_block_ids):
        step = pool.grouped_block_size[g]
        end = meta.pilot_boundary // step * step
        if not end or (state[g] and end != meta.pilot_boundary):
            continue
        missing = set(meta.local_block_ids[g])
        for start,stop,key,_,bid in db.process_token_key_strings_with_block_ids(
                end,meta.pilot_hashes,ids,0,kv_cache_group_id=g,skip_null_blocks=True):
            if bid not in missing or (state[g] and stop != meta.pilot_boundary):
                continue
            addr,size,actual = db.prepare_value(start,stop,ids,kv_cache_group_id=g,block_id=bid)
            if actual != bid or not bid:
                raise RuntimeError("invalid cache destination")
            keys.append(key)
            addresses.append(addr)
            sizes.append(size)
            blocks.append((g,bid))
    if not keys:
        return set()
    present = pool.m_store.exists(keys)
    hit = [i for i,val in enumerate(present) if val == 1]
    if not hit:
        return set()
    args = [[items[i] for i in hit] for items in (keys,addresses,sizes)]
    codes = pool.m_store.get(*args)
    if codes is None or len(codes) != len(hit):
        raise RuntimeError("missing Store GET result")
    return {blocks[i] for i,code in zip(hit,codes) if code == 0}


def split(meta, states, restored):
    local,indices = [],[]
    for g,(src,dst,state) in enumerate(zip(meta.remote_block_ids,meta.local_block_ids,states,strict=True)):
        if state:
            if len(src) != 1 or len(dst) > 1:
                raise ValueError("expected one aligned state block")
            pairs = enumerate(dst)
        else:
            if len(dst)>len(src) or list(meta.local_full_block_ids[g][len(src)-len(dst):len(src)]) != list(dst):
                raise ValueError("attention miss is not a suffix")
            pairs = enumerate(dst,len(src)-len(dst))
        needed = [(j,b) for j,b in pairs if (g,b) not in restored]
        indices.append([j for j,_ in needed])
        local.append([b for _,b in needed])
    return indices,local


def transfer(req):
    rid = req["request_id"]
    worker,meta,queued = plans.pop(rid)
    if not meta.num_external_tokens:
        return
    if not req["all_task_done"] or req["remote_handshake_port"] != meta.remote_port+worker.tp_rank:
        raise ValueError("unsupported multi-peer or reordered TP")
    begin = time.time_ns()
    hits = restore(meta,worker._is_mamba_group)
    indices,local = split(meta,worker._is_mamba_group,hits)
    event("restored",request=rid,rank=worker.tp_rank,queued=queued,get_start=begin,
          hits=len(hits),missing=list(map(len,local)))
    pull(worker,req,meta.pilot_ticket,indices,local)
