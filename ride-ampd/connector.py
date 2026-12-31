"""TP1 dense KV connector. All persistent storage is on the owning D."""
import json
from dataclasses import dataclass, field
from hashlib import sha256
from array import array

import threading
from queue import LifoQueue
from collections import deque


import torch
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorBase_V1, KVConnectorRole, KVConnectorMetadata,
)

from .common import BYTES, CFG, NAME, event, now, ROOT
from .wire import listen


@dataclass
class Step(KVConnectorMetadata):
    prefill: list = field(default_factory=list)
    decode: int = 0
    micro: str = ""
    ids: list = field(default_factory=list)
    scheduled: int = 0


def wire_interval(x):
    return x['lo'],x['hi']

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
        self.names = {}
        self.samples = deque()
        self.micro = {}
        self.box = {}
        self.worker = role == KVConnectorRole.WORKER

    # Scheduler
    def get_num_new_matched_tokens(self, request, num_computed_tokens):
        x = (request.kv_transfer_params or {}).get("ppd")
        if not x:
            return 0,False
        h=x['h']
        if self.prod:
            assert num_computed_tokens==0
            return h,False
        assert num_computed_tokens==h//128*128,(num_computed_tokens,h)
        target=x['n']-1 if x['wire'] else h
        return target-num_computed_tokens,False

    def update_state_after_alloc(self, request, blocks, num_external_tokens):
        x = (request.kv_transfer_params or {}).get("ppd")
        if not x:
            return
        rid = request.request_id
        assert request.num_preemptions == 0, "preemption: invalidate and investigate"
        assert len(request.prompt_token_ids) == x["n"] and proof(request.prompt_token_ids) == x["proof"]
        self.names[rid]=x["id"]
        self.req[rid] = dict(**x, ext=num_external_tokens, transfer_proof=proof(request.prompt_token_ids[:-1]))
        if x.get("micro"):
            self.micro[rid] = x["micro"]

    def build_connector_meta(self, scheduler_output):
        o = scheduler_output
        m = Step(scheduled=now())
        pre = set()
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
                assert done==(x["n"]-1 if not self.prod and x["wire"] else x["h"])
            assert 0 < done+take <= x["n"] and len(x["ids"])*self.page >= done+take
            last = done+take == x["n"]
            pre.add(rid)
            m.prefill.append(dict(x, ids=x["ids"].copy(), done=done, take=take, last=last, first=first))
            if last:
                del self.req[rid]
        m.decode = len(o.num_scheduled_tokens)-len(m.prefill)
        m.ids=[self.names[k] for k in o.num_scheduled_tokens if k not in pre and k in self.names]
        if m.prefill or m.ids:
            assert len(m.ids)==m.decode and all(v==1 for k,v in o.num_scheduled_tokens.items() if k not in pre)
        if self.micro:
            m.micro = next((self.micro[k] for k in o.num_scheduled_tokens if k in self.micro), "")
        return m

    def request_finished(self, request, block_ids):
        rid = request.request_id
        self.names.pop(rid, None)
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
            assert len(t)==2
            if not self.tensors:
                event("layout", layers=len(kv_caches), shape=list(t[0].shape),
                      strides=list(t[0].stride()), dtype=str(t[0].dtype))
            for plane in t:
                assert plane.is_contiguous() and plane.dtype==torch.bfloat16, plane.stride()
                assert plane.shape[1]==self.page and plane.numel()==plane.shape[0]*self.page*1024
                self.tensors.append(plane.view(-1,1024))
        assert len(self.tensors) == 96
        # Fixed scratch for a single forward and in-flight network payloads.
        # Nothing in this staging area can be looked up by a future turn.
        capacity = CFG["seq_len"]*BYTES
        self.scratch = torch.empty(capacity, dtype=torch.uint8, device=self.tensors[0].device)
        self.slots = LifoQueue()
        for _ in range(1 if self.prod else 2):
            self.slots.put(torch.empty(capacity, dtype=torch.uint8, pin_memory=True))
        # A queued history RX may own the last slot while the previous
        # forward exports its result. TX must never borrow a receive slot.
        self.export_slot=torch.empty(capacity,dtype=torch.uint8,pin_memory=True)
        if not self.prod:
            self.export_device=self.tensors[0].device
            # Ascend FULL graph updates are a sequence of host calls. A
            # foreign CopyNpuToNpu submitted between begin and end can be
            # mistaken for a graph task (507009). Guard only the graph
            # parameter update and D export. Neither TCP nor attention
            # execution holds this lock. The installed package is untouched.
            from vllm_ascend.worker import model_runner_v1 as runner
            self.export_stream=torch.npu.Stream(device=self.export_device)
            self.graph_guard=threading.Lock()
            update=runner.update_full_graph_params
            def guarded_update(*args,**kwargs):
                with self.graph_guard:
                    return update(*args,**kwargs)
            runner.update_full_graph_params=guarded_update
            self.export_stage=torch.empty_like(self.scratch)
        self.server = listen(self.box, self.slots,self.export)

    def export(self,q):
        # An independent D2H stream reads only the held immutable history.
        assert not self.prod and q['lo']==0
        m=json.loads((ROOT/'live'/q['sid']).read_bytes())
        assert m['inst']==NAME and m['h']==q['hi'] and m['joined']==q['proof']
        t=now()
        with self.graph_guard,torch.inference_mode(),torch.npu.device(self.export_device),torch.npu.stream(self.export_stream):
            locked=now()
            self.move(dict(q,ids=m['ids']),self.export_slot,0,q['hi'],False,self.export_stage)
            end=now()
            data=self.export_slot[:q['hi']*BYTES].numpy().tobytes()
        event('stage',q['id'],begin=t,locked=locked,dma_end=end,size=len(data),wire_start=0,wire_end=q['hi'])
        return data

    def move(self, x, slot, start, end, upload, scratch=None, complete=None):
        # One contiguous PCIe DMA. Scatter only the missing positions on D.
        # Both formats are layer-major. Indices into physical KV pages
        # remain absolute. Only the compact staging buffer is rebased.
        lo,hi=wire_interval(x)
        assert lo<=start<end<=hi
        n = hi-lo
        size = n*BYTES
        stage = (self.scratch if scratch is None else scratch)[:size]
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
        if complete is not None:complete.record()
        torch.npu.current_stream().synchronize()

    def start_load_kv(self, forward_context, **kwargs):
        m = self._get_connector_metadata()
        self.entered=now()
        for x in m.prefill:
            assert x['first'] and x['last']
            h=x['h']
            if self.prod:
                if h:
                    self.load(dict(x,lo=0,hi=h,proof=x['history_proof']))
            else:
                a=x['apc']
                if h>a:
                    # The new partial page is a private vLLM allocation.
                    i=x['held'][a//self.page]*self.page
                    j=x['ids'][a//self.page]*self.page
                    assert i!=j and 0<h-a<self.page
                    for plane in self.tensors:
                        plane[j:j+h-a].copy_(plane[i:i+h-a])
                        if x['audit']:assert torch.equal(plane[j:j+h-a],plane[i:i+h-a])
                    event('tail',x['id'],start=a,end=h,checked=x['audit'])
                if x['wire']:
                    self.load(dict(x,proof=x['transfer_proof']))
        # Retire completed NPU events during later forwards. Never poll in a loop
        # for a busy device. A short post-run request flushes the last record.
        while self.samples and self.samples[0][1].query():
            a,b,rid,data=self.samples.popleft()
            event("batch",rid,ms=float(a.elapsed_time(b)),**data)
        self.timing=None
        if m.prefill or m.ids:
            self.timing=(torch.npu.Event(enable_timing=True),torch.npu.Event(enable_timing=True))
            self.forward=now()
            self.timing[0].record()

    def load(self,x):
        t = now()
        rid = x["id"]
        data, key = self.box.pop(rid)
        lo,hi=wire_interval(x)
        width=hi-lo
        assert key == x["proof"] and len(data) >= BYTES*width
        start,end=lo,hi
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
        if self.timing is not None:
            a,b=self.timing
            b.record()
            returned=now()
            ids=[e["id"] for e in m.prefill]
            data=dict(schedule=m.scheduled, enter=self.entered, begin=self.forward,
                      returned=returned, dec=m.ids, pf=ids, nt=sum(e["take"] for e in m.prefill))
            self.samples.append((a,b,(ids or m.ids)[0],data))
            self.timing=None
        if m.micro:
            event("micro", m.micro, decode=m.decode,
                  prefill=[(e["id"], e["take"]) for e in m.prefill])
        for x in m.prefill:
            rid = x["id"]
            event("step", rid, n=x["n"], apc=x["apc"], ext=x["ext"],
                  start=x["done"], take=x["take"], last=x["last"], dec=m.decode)
            if self.prod and x["last"] and x["wire"]:
                t = now()
                assert x["wire"] and rid not in self.box
                slot = self.export_slot
                lo,hi=wire_interval(x)
                # The host may return long before the end of the forward.
                # Time copies on the same stream starting at forward end.
                copied=torch.npu.Event(enable_timing=True)
                self.move(x, slot, lo, hi, False,complete=copied)
                dma_end = now()
                buf = slot[:BYTES*(hi-lo)].numpy().tobytes()
                self.box[rid] = (buf, x["proof"])
                event("stage", rid, begin=t, dma_end=dma_end, copy_ms=float(b.elapsed_time(copied)), size=len(buf), wire_start=lo, wire_end=hi)

    def wait_for_layer_load(self, layer_name):
        pass

    def save_kv_layer(self, layer_name, kv_layer, attn_metadata, **kwargs):
        pass
