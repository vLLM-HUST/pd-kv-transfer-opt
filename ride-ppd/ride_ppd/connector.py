"""External vLLM v1 connector, Ascend dense attention, TP=1.

The producer snapshots its computed prompt before freeing any page. The
ordinary scheduler sees received tokens as synchronous external hits on D.
A local append takes the regular APC and chunked prefill path with zero hits
from this connector. No device pointer or page is shared between processes.
"""
from dataclasses import dataclass, field
from hashlib import sha256
from array import array

from queue import LifoQueue

import torch
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorBase_V1, KVConnectorRole, KVConnectorMetadata,
)

from .common import BYTES, CFG, NAME, event, now, wire_interval
from .wire import listen


@dataclass
class Step(KVConnectorMetadata):
    prefill: list = field(default_factory=list)
    decode: int = 0
    micro: str = ""


def proof(ids):
    return sha256(array("I", ids)).hexdigest()


def ranges(ids, start, end, page):
    """Coalesce physical pages. Never read slack beyond actual token count."""
    i = start
    while i < end:
        b, offset = divmod(i, page)
        physical = ids[b] * page + offset
        j = min(end, (b+1)*page)
        while j < end and ids[j//page] == ids[j//page-1]+1:
            j = min(end, j+page)
        yield i, j, physical
        i = j


class HostTCP(KVConnectorBase_V1):
    def __init__(self, vllm_config, role, kv_cache_config=None):
        super().__init__(vllm_config, role, kv_cache_config)
        self.prod = self._kv_transfer_config.is_kv_producer
        self.page = vllm_config.cache_config.block_size
        assert self.prod == NAME.startswith("P")
        assert self.page == CFG["block_size"] and vllm_config.parallel_config.tensor_parallel_size == 1
        self.req = {}
        self.micro = {}
        self.box = {}
        self.worker = role == KVConnectorRole.WORKER

    # Scheduler
    def get_num_new_matched_tokens(self, request, num_computed_tokens):
        x = (request.kv_transfer_params or {}).get("ppd")
        if x and not self.prod and x["wire"]:
            return max(0, len(request.prompt_token_ids)-1-num_computed_tokens), False
        return 0, False

    def update_state_after_alloc(self, request, blocks, num_external_tokens):
        x = (request.kv_transfer_params or {}).get("ppd")
        if not x:
            return
        rid = request.request_id
        assert request.num_preemptions == 0, "preemption: invalidate and investigate"
        assert len(request.prompt_token_ids) == x["n"] and proof(request.prompt_token_ids) == x["proof"]
        self.req[rid] = dict(**x, ext=num_external_tokens)
        if x.get("micro"):
            self.micro[rid] = x["micro"]

    def build_connector_meta(self, scheduler_output):
        o = scheduler_output
        m = Step()
        rows = [(r.req_id, r.num_computed_tokens, r.block_ids) for r in o.scheduled_new_reqs]
        c = o.scheduled_cached_reqs
        if c.resumed_req_ids:
            raise RuntimeError("unexpected resumed request")
        for i, rid in enumerate(c.req_ids):
            if rid in self.req:
                rows.append((rid, c.num_computed_tokens[i], c.new_block_ids[i]))
        for rid, done, new in rows:
            if rid not in self.req:
                continue
            x = self.req[rid]
            take = o.num_scheduled_tokens[rid]
            first = "ids" not in x
            if first:
                x["ids"] = []
                x["apc"] = done - x["ext"]
                assert x["apc"] >= 0 and x["apc"] % self.page == 0
            if new:
                assert len(new) == 1
                x["ids"].extend(new[0])
            if x["ext"]:
                assert o.has_sync_kv_loads and done == x["n"] - 1 and not self.prod
            assert 0 < done+take <= x["n"] and len(x["ids"])*self.page >= done+take
            last = done+take == x["n"]
            m.prefill.append(dict(x, ids=x["ids"].copy(), done=done, take=take, last=last, first=first))
            if last:
                del self.req[rid]
        m.decode = len(o.num_scheduled_tokens)-len(m.prefill)
        if self.micro:
            m.micro = next((self.micro[k] for k in o.num_scheduled_tokens if k in self.micro), "")
        return m

    def request_finished(self, request, block_ids):
        rid = request.request_id
        self.req.pop(rid, None)
        self.micro.pop(rid, None)
        x = (request.kv_transfer_params or {}).get("ppd")
        if x:
            event("finish", x["id"], outputs=len(request.output_token_ids),
                  preemptions=request.num_preemptions, status=request.status.name)
        return False, None

    # Worker
    def register_kv_caches(self, kv_caches):
        self.tensors = []
        for k in sorted(kv_caches):
            t = kv_caches[k]
            if not self.tensors:
                event("layout", layers=len(kv_caches), shape=list(t.shape),
                      strides=list(t.stride()), dtype=str(t.dtype))
            assert t.dtype == torch.bfloat16 and list(t.shape[1:]) == [2, self.page, 1024], t.shape
            for plane in (t[:, 0], t[:, 1]):
                assert plane.is_contiguous(), t.stride()
                self.tensors.append(plane.view(-1, 1024))
        assert len(self.tensors) == 96
        # Fixed scratch for a single forward and in-flight network payloads.
        # Nothing in this staging area can be looked up by a future turn.
        capacity = CFG["seq_len"]*BYTES
        self.scratch = torch.empty(capacity, dtype=torch.uint8, device=self.tensors[0].device)
        self.slots = LifoQueue()
        for _ in range(1 if self.prod else 2):
            self.slots.put(torch.empty(capacity, dtype=torch.uint8, pin_memory=True))
        self.server = listen(self.box, self.slots)

    def move(self, x, slot, start, end, upload):
        # One contiguous PCIe DMA. Scatter only the missing positions on D.
        # Both formats are layer-major. Indices into physical KV pages
        # remain absolute. Only the compact staging buffer is rebased.
        lo,hi=wire_interval(x)
        assert lo<=start<end<=hi
        n = hi-lo
        size = n*BYTES
        stage = self.scratch[:size]
        if upload:
            stage.copy_(slot[:size], non_blocking=True)
        layers = stage.view(torch.bfloat16).view(96, n, 1024)
        spans = list(ranges(x["ids"], start, end, self.page))
        for k, t in enumerate(self.tensors):
            for i, j, offset in spans:
                dev = t[offset:offset+j-i]
                part = layers[k, i-lo:j-lo]
                if upload:
                    dev.copy_(part, non_blocking=True)
                else:
                    part.copy_(dev, non_blocking=True)
        if not upload:
            slot[:size].copy_(stage, non_blocking=True)
        torch.npu.current_stream().synchronize()

    def start_load_kv(self, forward_context, **kwargs):
        m = self._get_connector_metadata()
        if self.prod:
            return
        for x in m.prefill:
            if not x["wire"] or not x["first"]:
                continue
            t = now()
            rid = x["id"]
            data, key = self.box.pop(rid)
            lo,hi=wire_interval(x)
            width=hi-lo
            assert key == x["proof"] and len(data) >= BYTES*width
            start, end = x["apc"], x["n"]-1
            assert end-start == x["ext"]
            if "resident_history" in x and (lo,hi)!=(start,end):
                raise RuntimeError("D residency assumption violated before loading KV")
            digest = None
            if end > start:
                self.move(x, data, start, end, True)
                if x["audit"]:
                    # Compare a D2H readback of every byte we restored.
                    check = torch.empty(width*BYTES, dtype=torch.uint8, pin_memory=True)
                    self.scratch[:width*BYTES].zero_()
                    self.move(x, check, start, end, False)
                    h = sha256()
                    for k in range(96):
                        span = slice((k*width+start-lo)*2048, (k*width+end-lo)*2048)
                        assert torch.equal(data[span], check[span])
                        h.update(memoryview(check[span].numpy()))
                    digest = h.hexdigest()
            self.slots.put(data)
            event("load", rid, begin=t, start=start, end=end, copied=end-start, checked=digest)

    def wait_for_save(self):
        m = self._get_connector_metadata()
        if m.micro:
            event("micro", m.micro, decode=m.decode,
                  prefill=[(e["id"], e["take"]) for e in m.prefill])
        for x in m.prefill:
            rid = x["id"]
            event("step", rid, n=x["n"], apc=x["apc"], ext=x["ext"],
                  start=x["done"], take=x["take"], last=x["last"], dec=m.decode)
            if self.prod and x["last"]:
                t = now()
                assert x["wire"] and rid not in self.box
                slot = self.slots.get_nowait()
                lo,hi=wire_interval(x)
                self.move(x, slot, lo, hi, False)
                dma_end = now()
                buf = slot[:BYTES*(hi-lo)].numpy().tobytes()
                self.slots.put(slot)
                self.box[rid] = (buf, x["proof"])
                event("stage", rid, begin=t, dma_end=dma_end, size=len(buf), wire_start=lo, wire_end=hi)

    def wait_for_layer_load(self, layer_name):
        pass

    def save_kv_layer(self, layer_name, kv_layer, attn_metadata, **kwargs):
        pass
