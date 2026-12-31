"""vLLM 0.23.0 TP1 hooks. D owns full native pages plus its last partial page."""
import json
from .common import ROOT, NAME, event, now
from .connector import proof
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.request_queue import FCFSRequestQueue

def tag(r):
    return (r.kv_transfer_params or {}).get('ppd')

def publish(file,obj):
    tmp=file.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj,separators=(',',':')))
    tmp.replace(file)

class Priority(AsyncScheduler):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.pins={}
        self.live=ROOT/'live'
        self.live.mkdir(exist_ok=True)
        self.reading=None
        self.sample()

    def sample(self):
        u=self.kv_cache_manager.usage
        if u!=self.reading:
            self.reading=u
            publish(self.live/NAME,dict(ns=now(),usage=u))

    def schedule(self):
        # Local Prefill takes one entire forward, temporarily pausing Decode.
        # A remote handoff computing its final logit is a Decode arrival.
        waiting=self.waiting
        local=None
        if NAME.startswith('D'):
            for r in waiting:
                x=tag(r)
                if x and not x['wire']:
                    local=r
                    break
        if local is not None:
            assert not self.skipped_waiting and len(local.prompt_token_ids)<=self.max_num_scheduled_tokens
            waiting.remove_request(local)
            self.waiting=FCFSRequestQueue([local])
            for r in self.running:
                r.next_decode_eligible_step=self.current_step+2
            event('pause',tag(local)['id'],running=len(self.running))
        out=super().schedule()
        if local is not None:
            assert not self.waiting and list(out.num_scheduled_tokens)==[local.request_id]
            self.waiting=waiting
        self.sample()
        return out

    def add_request(self,request,*args,**kwargs):
        x=tag(request)
        if x and NAME.startswith('D') and x['h']:
            blocks,h,joined=self.pins[x['sid']]
            assert h==x['h'] and proof(request.prompt_token_ids[:h+1])==joined
            x['held']=[b.block_id for b in blocks]
        return super().add_request(request,*args,**kwargs)

    def _update_request_with_output(self,request,new_token_ids):
        x=tag(request)
        if x and NAME.startswith('D') and new_token_ids and x.pop('held',None) is not None:
            blocks,h,_=self.pins.pop(x['sid'])
            self.kv_cache_manager.block_pool.free_blocks(blocks)
            (self.live/x['sid']).unlink()
            event('unpin',x['id'],h=h)
        return super()._update_request_with_output(request,new_token_ids)

    def _free_request(self,request,*args,**kwargs):
        x=tag(request)
        if x and NAME.startswith('D') and x['keep'] and request.status.name=='FINISHED_LENGTH_CAPPED':
            assert x['sid'] not in self.pins
            ids=list(request.prompt_token_ids)+list(request.output_token_ids)
            h=len(ids)-1
            assert h==request.num_computed_tokens
            blocks=list(self.kv_cache_manager.get_blocks(request.request_id).blocks[0])[:(h+127)//128]
            assert len(blocks)==(h+127)//128
            self.kv_cache_manager.block_pool.touch(blocks)
            joined=proof(ids)
            self.pins[x['sid']]=(blocks,h,joined)
            publish(self.live/x['sid'],dict(inst=NAME,h=h,joined=joined,
                    ids=[b.block_id for b in blocks]))
            event('pin',x['id'],h=h,joined=joined,pages=len(blocks))
        ret=super()._free_request(request,*args,**kwargs)
        self.sample()
        return ret
