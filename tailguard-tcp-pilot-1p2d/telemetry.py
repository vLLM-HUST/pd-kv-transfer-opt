"""Instrument private package trees after the smoke test, before both arms."""
from pathlib import Path
from patch import change
import sys

base = Path(sys.argv[1])
change(base/"vllm_ascend/worker/model_runner_v1.py",[
    ("        if _exp2.enabled:\n            _exp2.collect_forwards()",
     """        self.pilot_begin = __import__("time").time_ns()
        self.pilot_batch = dict(scheduler_output.num_scheduled_tokens)
        if _exp2.enabled:
            _exp2.collect_forwards()"""),
    ('        if pilot_ids:\n            __import__("host_tcp").event("sample_step",step_ns=pilot_step,requests=pilot_ids)',
     '''        if __import__("torch").distributed.get_rank()==0:
            __import__("host_tcp").event("sample_step",step_ns=pilot_step,begin=self.pilot_begin,
                                          batch=self.pilot_batch,requests=pilot_ids)''')])
change(base/"vllm/v1/core/sched/scheduler.py",[
    ("        return scheduler_output\n",
     """        if num_scheduled_tokens:
            __import__("host_tcp").event("schedule", scheduled=num_scheduled_tokens,
                    waiting={r.request_id:r.status.name for r in self.waiting},
                    running=[r.request_id for r in self.running])
        return scheduler_output
""")])
change(base/"vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/pool_scheduler.py",[
    ("        prompt_token_len = len(request.prompt_token_ids)\n",
     """        __import__("host_tcp").event("lookup",request=request.request_id,hbm=num_computed_tokens)
        prompt_token_len = len(request.prompt_token_ids)
"""),
    ("        self.load_specs[request.request_id] = LoadSpec(",
     """        __import__("host_tcp").event("dram",request=request.request_id,additional=need_to_allocate)
        self.load_specs[request.request_id] = LoadSpec(""")])
