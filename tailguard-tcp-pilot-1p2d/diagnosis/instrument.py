"""Apply after the original pilot patches and telemetry, to an isolated package copy."""
from pathlib import Path
import sys
from patch import change

base=Path(sys.argv[1])
core=base/"vllm/v1/core"
asc=base/"vllm_ascend"
if sys.argv[2]=="112":
    path=asc/"core/recompute_scheduler.py"
    change(path,[("                        partial_group_hit_selected = hit_diverged",
                  """                        __import__('block_diag').apc(self.kv_cache_manager, request, num_new_local_computed_tokens)
                        partial_group_hit_selected = hit_diverged""")])
else:
    path=core/"sched/scheduler.py"
    lines=path.read_text().splitlines(True)
    reasons={837:"input_budget",842:"seq_cap",853:"batch",866:"blocked_status",877:"stale",
             892:"lora",932:"lookup_pending",981:"encoder",1003:"encoder",1017:"defer",
             1046:"padding",1062:"chunk",1076:"alignment",1113:"lookahead",1166:"allocation",1227:"async"}
    for n,why in reasons.items():
        old=lines[n-1]
        assert old.strip() in ("continue","break"), (n,old)
        lines[n-1]=old.replace(old.strip(),f'_bd.reason = "{why}"')+old
    path.write_text("".join(lines))
    change(path,[
        ("        self.current_step += 1","        import block_diag as _bd\n        _bd.enter()\n        self.current_step += 1"),
        ("                    ) = self._get_local_prefix_cache_hit(request)",
         """                    ) = self._get_local_prefix_cache_hit(request)
                    _bd.apc(self.kv_cache_manager, request, num_new_local_computed_tokens)"""),
        ("                        ext_tokens, load_kv_async = (",
         """                        _bd_start = _bd.time_ns()
                        ext_tokens, load_kv_async = ("""),
        ("                        if ext_tokens is None:",
         """                        _bd.query += _bd.time_ns()-_bd_start
                        if ext_tokens is None:"""),
        ("        return scheduler_output\n",
         """        _bd.leave(self,token_budget,num_scheduled_tokens,preempted_reqs)
        return scheduler_output
"""),
        ("        delay_free_blocks |= connector_delay_free_blocks",
         """        delay_free_blocks |= connector_delay_free_blocks
        __import__('block_diag').finish(self.kv_cache_manager,request,delay_free_blocks)"""),
        ("            self.kv_cache_manager.free(request)\n            return\n        blocks =",
         """            self.kv_cache_manager.free(request)
            __import__('block_diag').released(self.kv_cache_manager,request)
            return
        blocks ="""),
        ('            logger.debug("Finished sending KV transfer for request %s", req_id)',
         """            __import__('host_tcp').event('ack',request=req_id)
            logger.debug("Finished sending KV transfer for request %s", req_id)""")])
    change(core/"kv_cache_manager.py",[
        ("            if required_blocks > self.block_pool.get_num_free_blocks():",
         """            if required_blocks > self.block_pool.get_num_free_blocks():
                __import__('block_diag').fail(self,request,'full',required_blocks,watermark_blocks,0)"""),
        ("        if required_blocks > available_blocks:",
         """        if required_blocks > available_blocks:
            __import__('block_diag').fail(self,request,'chunk',required_blocks,watermark_blocks,reserved_blocks)""")])
    change(asc/"distributed/kv_transfer/kv_pool/ascend_store/pool_worker.py",[
        ("    def start_load_kv(self, metadata: AscendConnectorMetadata):",
         """    def start_load_kv(self, metadata: AscendConnectorMetadata):
        return __import__('block_diag').restore(self,metadata,self._diag_original_load)

    def _diag_original_load(self, metadata: AscendConnectorMetadata):""")])
