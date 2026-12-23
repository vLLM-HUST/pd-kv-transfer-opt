"""Extend the set of PD actions with a request for a reusable prefix state.

P and D use the same Host TCP ticket and two-rank acknowledgement as a
normal handoff. P gets an explicit prefix of length B, with no extra token
to drop. D can already own all the attention pages but still need h(B).
"""
from pathlib import Path
import ast
import json
from textwrap import indent
import shutil
from consumer_overlay import MOON, PLANNER, BREF, POOL_REF, SCHED, digest


def producer(source, out, borrow=False):
    """Opt-in only. Full prompt hits at B must never pretend to contain h(B-1)."""
    base=source/'vllm_ascend';dst=out/'vllm_ascend'
    spec={**BREF,PLANNER:POOL_REF[PLANNER]}
    assert not out.exists()
    assert all(digest(base/f)==h for f,h in spec.items())
    shutil.copytree(base,dst,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    hook='            self._truncate_request_for_prefill(request)'
    # The client submitted exactly B. A normal P request still drops its final
    # prompt position. At least one position is needed for the API's sample;
    # limit the hybrid pool to a strictly earlier *whole* checkpoint.
    pool='            if token_len < self.cache_transfer_granularity:'
    edits=[
        (MOON,hook,"""            if "repair_end" in params:
                b = params["repair_end"]
                assert b == len(request.prompt_token_ids) == request.num_prompt_tokens
                assert b > 0 and b % 2048 == 0 and self.need_truncate
            else:
                self._truncate_request_for_prefill(request)"""),
        (PLANNER,pool,"""            if (request.kv_transfer_params or {}).get("repair_end"):
                assert self.kv_role == "kv_producer" and not self.use_layerwise
                assert request.kv_transfer_params["repair_end"] == prompt_token_len
                assert prompt_token_len % 2048 == 0
                token_len = min(token_len, prompt_token_len - 2048)
""" + pool)]
    if borrow:
        # Ask P for B+1 actual input tokens. P can now see a full cached
        # state at B and pay only a one-token step. Transfer the untouched
        # B block. The extra output is never exposed as a decoded token.
        edits[0]=(MOON,hook,edits[0][2].replace(
            'if "repair_end" in params:',
            '''if "borrow_at" in params:
                b = params["borrow_at"]
                assert b + 1 == len(request.prompt_token_ids) == request.num_prompt_tokens
                assert b > 0 and b % 2048 == 0 and self.need_truncate
            elif "repair_end" in params:'''))
        orig="""        num_prompt_blocks = math.ceil(len(request.prompt_token_ids) / self.block_size)
        computed_block_ids = self._get_transfer_block_ids(block_ids, len(request.prompt_token_ids))"""
        edits.append((MOON,orig,"""        boundary = params.get("borrow_at", len(request.prompt_token_ids))
        num_prompt_blocks = math.ceil(boundary / self.block_size)
        computed_block_ids = self._get_transfer_block_ids(block_ids, boundary)
        if params.get("borrow_at"):
            assert boundary + 1 == len(request.prompt_token_ids)
            assert request.num_computed_tokens >= boundary
            assert list(map(len, computed_block_ids)) == [boundary//2048,1,1,1]
            assert all(b > 0 for group in computed_block_ids for b in group)"""))
    for name,old,new in edits:
        f=dst/name
        s=f.read_text()
        assert s.count(old)==1,(name,old,s.count(old))
        s=s.replace(old,new)
        ast.parse(s);f.write_text(s)
    obj=dict(before=spec,after={f:digest(dst/f) for f in spec},borrow=borrow)
    (out/'manifest.json').write_text(json.dumps(obj,indent=2)+'\n')
    print(obj)


def consumer_hooks():
    # A scalar attention hit is not a common prefix. If it reaches B, using
    # it as computed progress would suppress the asynchronous state load.
    # The allocator can accept hashed full-attention blocks for the whole span
    # and pad the recurrent groups up to the missing final checkpoint. Keep
    # those attention refs, and only count *jointly* usable prior progress.
    find='                    partial_group_hit_selected = hit_diverged'
    change=find+"""
                    repair = (request.kv_transfer_params or {}).get("repair_end")
                    if repair is not None and (request.kv_transfer_params or {}).get("do_remote_prefill"):
                        assert repair == request.kv_transfer_params["prefix_boundary"]
                        assert 0 < repair < request.num_prompt_tokens - 1 and repair % 2048 == 0
                        assert self.block_size == 2048 and not self.num_spec_tokens
                        request.kv_transfer_params.pop("repair_attention", None)
                        if num_new_local_computed_tokens >= repair:
                            # All requested attention pages are local. Keep
                            # them referenced while the missing state arrives.
                            blocks = new_computed_blocks.blocks
                            npage = repair // 2048
                            assert len(blocks) == 4 and len(blocks[0]) >= npage
                            assert all(b.block_hash is not None and not b.is_null for b in blocks[0][:npage])
                            assert hit_diverged and all(len(bs) < npage for bs in blocks[1:])
                            request.kv_transfer_params["repair_attention"] = repair
                            num_new_local_computed_tokens = min(map(len, blocks[1:])) * 2048
                            assert num_new_local_computed_tokens < repair
"""
    # The transport still uses actual attention coverage to generate block
    # indices. It cannot infer this information from the common frontier.
    key='            params["num_computed_tokens"] = num_computed_tokens'
    alt='            params["num_computed_tokens"] = params.get("repair_attention", num_computed_tokens)'
    return [(SCHED,indent(find,'    '),indent(change,'    ')),(MOON,key,alt)]


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('source',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--borrow',action='store_true')
    a=p.parse_args()
    producer(a.source,a.out,a.borrow)
