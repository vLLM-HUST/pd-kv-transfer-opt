"""Bound interference by changing when a fresh stream can start.

Never use with speculative or multimodal inputs. This
module is called from a private copy of the Ascend scheduler, not the client.
A 'park' step leaves at least the last input token uncomputed. No response
tokens are held. A 'drain' step uses the original native decode path.
"""
from pathlib import Path

FLAG=Path('local_phase')


def decide(scheduler):
    # The client may remove the switch as the last stream finishes.
    # Open once so the worker cannot race a separate existence check.
    try:
        mode=FLAG.read_text().strip()
    except FileNotFoundError:
        return 'native'
    assert mode in ('separate','gate','pipeline','priority','small')
    assert not scheduler.num_spec_tokens
    active=scheduler.running
    if mode in ('priority','small'):
        if any(r.num_computed_tokens>=r.num_prompt_tokens for r in active):
            # Stable order among old streams and among the remaining prompts.
            active.sort(key=lambda r:r.num_computed_tokens<r.num_prompt_tokens)
            return mode
        return 'native'
    if mode=='pipeline':
        if any(r.num_computed_tokens>=r.num_prompt_tokens for r in active):
            return 'join'
        if active and all(r.num_computed_tokens==r.num_prompt_tokens-1 for r in active):
            return 'join'
        return 'fill'
    if any(r.num_computed_tokens>=r.num_prompt_tokens for r in active):
        return 'drain'
    if mode=='gate':
        return 'admit'
    if active and all(r.num_computed_tokens==r.num_prompt_tokens-1 for r in active):
        return 'drain'
    # There is either no ready batch yet, or one with unfinished chunks.
    # The physical capacity and normal FCFS admission policy remain binding.
    return 'park'


def clip(stage,request,computed,tokens):
    if stage not in ('park','fill') or not tokens:
        return tokens
    assert not request.has_encoder_inputs and not request.num_preemptions
    assert not (getattr(request,'kv_transfer_params',None) or {}).get('do_remote_prefill')
    assert computed<request.num_prompt_tokens
    return min(tokens,request.num_prompt_tokens-1-computed)


def select(stage,request,running):
    """A receipt of h(N-1) needs just one last input. A partial repair
    must wait like a fresh local prompt. Remote reads may start in either
    phase because they consume no forward positions on the requesting D.
    Returning False leaves the request in the native skipped-waiting queue.
    """
    if stage not in ('fill','join'):
        return stage,True
    if (request.kv_transfer_params or {}).get('do_remote_prefill'):
        return stage,True
    single=request.num_computed_tokens == request.num_prompt_tokens-1
    if stage=='join':
        return stage,single
    if not single:
        return stage,True
    if not running:
        return 'join',True
    return stage,False


def cached_last(stage,request,computed,loading,running):
    # A synchronous HBM/Store hit is only known after select(). When the
    # queue head already has N-1, parking would ask for zero work forever
    # on an idle server. A started fill must finish first. With running
    # work, zero new tokens stops admission until the parked batch finishes.
    if not loading and not running and computed==request.num_prompt_tokens-1:
        if stage=='park':return 'drain'
        if stage=='fill':return 'join'
    return stage


def hooks(path):
    run='                num_new_tokens = self._mamba_block_aligned_split(request, num_new_tokens)'
    # Indentation of this call site is versioned with SCHED in consumer_overlay.
    waiting="""                    num_new_tokens = self._mamba_block_aligned_split(
                        request,
                        num_new_tokens,
                        num_new_local_computed_tokens,
                        num_external_computed_tokens,
                    )"""
    top='        self.current_step += 1'
    admit='            while (self.waiting or self.skipped_waiting) and token_budget > 0:'
    ev='free_blocks=self.kv_cache_manager.block_pool.get_num_free_blocks(),'
    allow='                if not self._can_admit_waiting_request(request):'
    return [(path,top,top+'\n        import cohort\n        stream_stage = cohort.decide(self)'),
            (path,run,run+"""
            num_new_tokens = cohort.clip(stream_stage, request, request.num_computed_tokens, num_new_tokens)"""),
            (path,waiting,waiting+"""
                    stream_stage = cohort.cached_last(
                        stream_stage, request, num_computed_tokens, load_kv_async, self.running)
                    num_new_tokens = cohort.clip(stream_stage, request, num_computed_tokens, num_new_tokens)"""),
            (path,admit,admit+"""
                if stream_stage == "drain":
                    break"""),
            (path,allow,"""                stream_stage, may_start = cohort.select(stream_stage, request, self.running)
                if not may_start or not self._can_admit_waiting_request(request):"""),
            (path,ev,ev+' stream_stage=stream_stage,')]


def cap_hooks(path):
    # Enable vLLM's existing within-page chunk logic only while the token
    # budget is below the block size. Save the original threshold every step.
    start='        token_budget = self.max_num_scheduled_tokens'
    end='        return scheduler_output\n\n    def _build_kv_connector_meta('
    return [(path,start,start+"""
        old_threshold = self.scheduler_config.long_prefill_token_threshold
        if stream_stage == 'small':
            assert self.block_size == 2048 and not self.num_spec_tokens
            token_budget = min(token_budget, 512)
            self.scheduler_config.long_prefill_token_threshold = token_budget"""),
            (path,end,"""        if stream_stage == 'small':
            self.scheduler_config.long_prefill_token_threshold = old_threshold
"""+end)]
