"""Enable a controlled four-replica comparison on the frozen P scheduler.

Generate a separate package tree. Gate the policy on the same per-server
flag as the consumer; a normal producer always follows the original path.
The caller must switch the P flag explicitly around the replica experiment.
"""
from pathlib import Path
import ast
import json
from hashlib import sha256
import shutil

SCHED='v1/core/sched/scheduler.py'
FROZEN='19760626d57f3df7806057a59fbd2fde1a0d91f0aa0024326b4896b5c4704c44'


def mutate(s,borrow=False):
    run="""                num_new_tokens = self._mamba_block_aligned_split(
                    request, num_new_tokens
                )"""
    wait="""                        num_new_tokens = self._mamba_block_aligned_split(
                            request,
                            num_new_tokens,
                            num_new_local_computed_tokens,
                            num_external_computed_tokens,
                        )"""
    gate='            while (self.waiting or self.skipped_waiting) and token_budget > 0:'
    step='        self.current_step += 1'
    event='__import__("host_tcp").event("schedule", scheduled=num_scheduled_tokens,'
    replacements=[
        (step,step+"""
        import cohort
        stream_stage = cohort.decide(self)
        assert stream_stage in ('native','park','drain')"""),
        (run,run+"""
            num_new_tokens = cohort.clip(stream_stage, request, request.num_computed_tokens, num_new_tokens)"""),
        (wait,wait+"""
                        stream_stage = cohort.cached_last(
                            stream_stage, request, num_computed_tokens, load_kv_async, self.running)
                        num_new_tokens = cohort.clip(stream_stage, request, num_computed_tokens, num_new_tokens)"""),
        (gate,gate+"""
                if stream_stage == 'drain':
                    break"""),
        (event,event+" stream_stage=stream_stage,")]
    if borrow:
        # Normally the B+1 step releases the full-page states at B when
        # handing off. Keep them referenced until the normal transfer ACK.
        # No progress is advertised to the receiver past the requested B.
        free="""        self.kv_cache_manager.remove_skipped_blocks(
            request_id=request.request_id,
            processed_computed_tokens=max(
                0, request.num_computed_tokens - request.num_in_flight_tokens
            ),
            num_prompt_tokens=request.num_prompt_tokens,
        )"""
        replacements.append((free,"""        safe = max(0, request.num_computed_tokens - request.num_in_flight_tokens)
        borrow = (request.kv_transfer_params or {}).get("borrow_at")
        if borrow:
            assert kv_transfer_config.is_kv_producer and not self.num_spec_tokens
            assert request.num_prompt_tokens == borrow + 1 and borrow % 2048 == 0
            safe = min(safe, borrow)
        self.kv_cache_manager.remove_skipped_blocks(
            request_id=request.request_id,
            processed_computed_tokens=safe,
            num_prompt_tokens=request.num_prompt_tokens,
        )"""))
    for key,rep in replacements:
        assert s.count(key)==1,(key,s.count(key))
        s=s.replace(key,rep)
    ast.parse(s)
    return s


def overlay(src,dst,borrow=False):
    assert not dst.exists()
    base=src/'vllm'
    assert sha256((base/SCHED).read_bytes()).hexdigest()==FROZEN
    new=mutate((base/SCHED).read_text(),borrow)
    target=dst/'vllm'
    shutil.copytree(base,target,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    (target/SCHED).write_text(new)
    after=sha256((target/SCHED).read_bytes()).hexdigest()
    assert after!=FROZEN
    (dst/'manifest.json').write_text(json.dumps(dict(before=FROZEN,after=after,borrow=borrow))+'\n')
    print('phase overlay',after)


if __name__=='__main__':
    import sys
    overlay(Path(sys.argv[1]),Path(sys.argv[2]),'--borrow' in sys.argv[3:])
