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
REF={SPLIT:'d7f5e7aafaae88e4a809dbb227cf03d4eceaf9459e151b060b3677d73ffbb0b2',
     SCHED:'3f12eb8dc19bbbbeb9eb642b5668abb27eea5d3d0d12415bce38a2207bac23d9'}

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


def overlay(source,out):
    src=source/'vllm_ascend'
    assert not out.exists()
    assert all(digest(src/p)==h for p,h in REF.items())
    dst=out/'vllm_ascend'
    shutil.copytree(src,dst,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    for path,pattern,patch in [(SPLIT,ORIGINAL,LOCAL),(SCHED,LOG,EXTRA)]:
        f=dst/path
        s=f.read_text()
        assert s.count(pattern)==1
        edited=s.replace(pattern,patch)
        ast.parse(edited)
        f.write_text(edited)
    manifest=dict(before=REF,after={f:digest(dst/f) for f in REF})
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(manifest)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('source',type=Path)
    p.add_argument('out',type=Path)
    a=p.parse_args()
    overlay(a.source,a.out)
