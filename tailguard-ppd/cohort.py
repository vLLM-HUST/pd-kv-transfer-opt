"""Bound interference by changing when a fresh stream can start.

For local prefills only, never with speculative or multimodal inputs. This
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
    assert mode in ('separate','gate')
    assert not scheduler.num_spec_tokens
    active=scheduler.running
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
    if stage!='park' or not tokens:
        return tokens
    assert not request.has_encoder_inputs and not request.num_preemptions
    assert not (getattr(request,'kv_transfer_params',None) or {}).get('do_remote_prefill')
    assert computed<request.num_prompt_tokens
    return min(tokens,request.num_prompt_tokens-1-computed)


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
    return [(path,top,top+'\n        import cohort\n        stream_stage = cohort.decide(self)'),
            (path,run,run+"""
            num_new_tokens = cohort.clip(stream_stage, request, request.num_computed_tokens, num_new_tokens)"""),
            (path,waiting,waiting+"""
                    num_new_tokens = cohort.clip(stream_stage, request, num_computed_tokens, num_new_tokens)"""),
            (path,admit,admit+"""
                if stream_stage == "drain":
                    break"""),
            (path,ev,ev+' stream_stage=stream_stage,')]
