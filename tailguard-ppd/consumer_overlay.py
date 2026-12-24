"""Build a private vLLM-Ascend overlay, leaving installed packages untouched.

The native Ascend consumer skips every Mamba prefill split. Restore the upstream
rule only for direct local prefills with no speculative verification. Log the
physical budget seen by the existing scheduler. Launch only D with this private
directory at the front of PYTHONPATH. The file in packages/ is not edited.
"""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import shutil

SPLIT='patch/platform/patch_mamba_block_aligned_split.py'
SCHED='core/recompute_scheduler.py'
MOON='distributed/kv_transfer/kv_p2p/mooncake_connector.py'
MANAGER='patch/platform/patch_mamba_manager.py'
MREF={MANAGER:'c962d7b4f0a1db456384b5e56d8dd5e124952127e7bcca7b9e4a35f11621bf53'}
BREF={MOON:'eab9bba6dae188e7ae742a2e783893a8f7cdc339ca6e6b7b3683c5ef9c1bc4b6'}
POOL='distributed/kv_transfer/kv_pool/ascend_store/'
WORKER=POOL+'pool_worker.py'
PLANNER=POOL+'pool_scheduler.py'
RUNNER='worker/model_runner_v1.py'
REF={SPLIT:'d7f5e7aafaae88e4a809dbb227cf03d4eceaf9459e151b060b3677d73ffbb0b2',
     SCHED:'3f12eb8dc19bbbbeb9eb642b5668abb27eea5d3d0d12415bce38a2207bac23d9'}
POOL_REF={RUNNER:'4e65e11bd2dddfae3f3a99f57496b2d0da061bb3314e699dca50327053feaa90',
          WORKER:'edd78b2175af6a3638bc6270ab7aa98c7071ff192d1f621eb2ad626310b16e30',
          PLANNER:'edf650926acf51f273c27f454965861817a13b8bcc00389abf2a087310c87595'}

ORIGINAL="""    if kv_transfer_config is not None and kv_transfer_config.is_kv_consumer:
        return num_new_tokens"""
LOCAL="""    if kv_transfer_config is not None and kv_transfer_config.is_kv_consumer:
        params = getattr(request, 'kv_transfer_params', None) or {}
        remote = params.get('do_remote_prefill', False)
        start = request.num_computed_tokens + num_new_local_computed_tokens + num_external_computed_tokens
        if (remote or self.num_spec_tokens or start >= request.num_prompt_tokens - 1
                or not __import__('pathlib').Path('align_local').is_file()):
            return num_new_tokens"""
LOG='__import__("host_tcp").event("schedule", scheduled=num_scheduled_tokens,'
EXTRA=LOG+"""
                    free_blocks=self.kv_cache_manager.block_pool.get_num_free_blocks(),"""


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def overlay(source,out,audit=False,sync=False,boundary=False,cohort=False,holes=False,graphs=False,repair=False,small=False,exact=False,session=False):
    src=source/'vllm_ascend'
    ref={**REF,**(POOL_REF if audit else {}),**(BREF if boundary else {}),**(MREF if holes else {})}
    assert not out.exists()
    assert all(digest(src/p)==h for p,h in ref.items())
    dst=out/'vllm_ascend'
    shutil.copytree(src,dst,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    changes=[(SPLIT,ORIGINAL,LOCAL),(SCHED,LOG,EXTRA)]
    if boundary:
        # Only opt-in handoffs. The original h(N-1) path remains intact.
        # Do not claim a remote progress point at or behind the local hit.
        original='actual = self._state_prefill_token_count(len(token_ids))'
        changes.extend([
            (MOON,original,original+"""
            if "prefix_boundary" in params:
                cut = params["prefix_boundary"]
                assert self.need_truncate and type(cut) is int
                assert num_computed_tokens < cut < actual
                assert cut % 2048 == 0 and cut == (actual // 2048) * 2048
                assert list(map(len, params["remote_block_ids"])) == [cut//2048, 1, 1, 1]
                actual = cut"""),
            (MOON,'m.pilot_boundary = len(req.prompt_token_ids)-1',
             'm.pilot_boundary = req.kv_transfer_params.get("prefix_boundary",len(req.prompt_token_ids)-1)'),
        ])
    if sync:
        # Port the contract in vllm/v1/core/sched/scheduler.py:1229-32
        # to the Ascend recompute scheduler. Async external handoffs have
        # continued to the next request before self.running.append().
        changes.extend([
            (SCHED,'scheduled_new_reqs: list[Request] = []',
             'has_sync_kv_loads = False\n        scheduled_new_reqs: list[Request] = []'),
            (SCHED,'self.running.append(request)',
             'self.running.append(request)\n                if num_external_computed_tokens > 0:\n                    assert not load_kv_async\n                    has_sync_kv_loads = True'),
            (SCHED,'recomputed_reqs=recomputed_reqs,\n        )',
             'recomputed_reqs=recomputed_reqs,\n            has_sync_kv_loads=has_sync_kv_loads,\n        )'),
            (SCHED,'free_blocks=self.kv_cache_manager.block_pool.get_num_free_blocks(),',
             'sync_load=has_sync_kv_loads, free_blocks=self.kv_cache_manager.block_pool.get_num_free_blocks(),'),
        ])
    if audit:
        changes.extend([
            (RUNNER,'mamba_utils.do_mamba_copy_block(preprocess_bufs)',
             'mamba_utils.do_mamba_copy_block(preprocess_bufs)\n                    __import__("state_probe").before_forward(self,scheduler_output,preprocess_bufs)'),
            (PLANNER,'if self.kv_role == "kv_consumer" and (not self.consumer_is_to_load or',
             'if self.kv_role == "kv_consumer" and (__import__("state_probe").mode()=="hbm" or not self.consumer_is_to_load or'),
            (WORKER,'ret = self.m_store.get(key_list_c, addr_list_c, size_list_c)',
             'ret = __import__("state_probe").read(self, request, key_list_c, addr_list_c, size_list_c, block_id_list_c)'),
            (WORKER,'request.current_event = current_event\n            send_thread.add_stored_request(request.req_id)',
             'request.current_event = current_event\n            __import__("state_probe").observe(self, request, "write")\n            send_thread.add_stored_request(request.req_id)'),
        ])
    if cohort:
        from cohort import hooks
        changes.extend(hooks(SCHED))
    if small:
        assert cohort
        from cohort import cap_hooks
        changes.extend(cap_hooks(SCHED))
    if graphs:
        assert audit
        # Read the actual descriptor, not the requested CLI configuration.
        changes.extend([
            (RUNNER,'num_encoder_reqs=len(scheduler_output.scheduled_encoder_inputs),\n                )',
             'num_encoder_reqs=len(scheduler_output.scheduled_encoder_inputs),\n                )\n                self.pilot_graph = (cudagraph_mode.name, int(batch_desc.num_tokens))'),
            (RUNNER,'batch=self.pilot_batch,requests=pilot_ids)',
             'batch=self.pilot_batch,requests=pilot_ids,graph=self.pilot_graph[0],padded=self.pilot_graph[1])'),
        ])
    if repair:
        assert graphs and boundary and sync
        from repair import consumer_hooks
        changes.extend(consumer_hooks())
    if exact:
        assert audit and sync
        from checkpoint import hooks
        changes.extend(hooks(MOON,RUNNER,SCHED,PLANNER))
    if session:
        assert audit and sync and boundary and not exact
        from session_cache import hooks
        changes.extend(hooks(MOON,RUNNER,SCHED,PLANNER,SPLIT))
    if holes:
        # Upstream uses a contiguous scan that stops at the first null block.
        # With two-page aligned advances there can be older, non-null states
        # behind holes. Keep the processed (not optimistic) token watermark.
        key='    def get_num_blocks_to_allocate('
        changes.append((MANAGER,key,"""    def remove_skipped_blocks(self, request_id, processed_computed_tokens, num_prompt_tokens=None):
        super().remove_skipped_blocks(request_id, processed_computed_tokens, num_prompt_tokens)
        if self.mamba_cache_mode != 'align' or self.num_speculative_blocks:
            return
        skipped = self.get_num_skipped_tokens(processed_computed_tokens)
        if skipped < self.block_size:
            return
        blocks = self.req_to_blocks.get(request_id)
        if not blocks:
            return
        # This is the same safe interval as SingleTypeKVCacheManager.
        # Dereference only positions still held by this request. Native
        # refcounting retains hashed blocks and other owners' references.
        end = min(len(blocks), skipped // self.block_size)
        freed = []
        for j in range(end - 1, -1, -1):
            block = blocks[j]
            if block != self._null_block:
                assert block.ref_cnt > 0
                freed.append(block)
                blocks[j] = self._null_block
        if freed:
            self.block_pool.free_blocks(freed)
            __import__('host_tcp').event('sparse_release', request=request_id,
                exclusive_stop=end, processed=processed_computed_tokens, count=len(freed))

""" + key))
    for path,pattern,patch in changes:
        f=dst/path
        s=f.read_text()
        assert s.count(pattern)==1,(path,pattern,s.count(pattern))
        edited=s.replace(pattern,patch)
        ast.parse(edited)
        f.write_text(edited)
    manifest=dict(before=ref,after={f:digest(dst/f) for f in ref})
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(manifest)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('source',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--audit',action='store_true')
    p.add_argument('--sync',action='store_true')
    p.add_argument('--boundary',action='store_true')
    p.add_argument('--cohort',action='store_true')
    p.add_argument('--holes',action='store_true')
    p.add_argument('--graphs',action='store_true')
    p.add_argument('--repair',action='store_true')
    p.add_argument('--small',action='store_true')
    p.add_argument('--exact',action='store_true')
    p.add_argument('--session',action='store_true')
    a=p.parse_args()
    overlay(a.source,a.out,a.audit,a.sync,a.boundary,a.cohort,a.holes,a.graphs,a.repair,a.small,a.exact,a.session)
