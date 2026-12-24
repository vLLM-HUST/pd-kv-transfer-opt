"""Align the single native backing allocation, preserving all plane offsets."""
from pathlib import Path
from patch import change
import sys

base = Path(sys.argv[1])/"vllm_ascend/worker"
change(base/"hybrid_cache.py",[
    ("    backing = torch.zeros(sizes.pop(), dtype=torch.int8, device=device)",
     """    capacity = sizes.pop()
    alignment = 2**21
    allocation = torch.zeros(capacity + alignment - 1, dtype=torch.int8, device=device)
    backing = allocation.narrow(0, (-allocation.data_ptr()) % alignment, capacity)
    assert backing.data_ptr() % alignment == 0""")])
change(base/"model_runner_v1.py",[
    ("        sampled = sampler_output.sampled_token_ids\n        cursors =",
     """        sampled = sampler_output.sampled_token_ids
        import time as pilot_time
        pilot_step = pilot_time.time_ns()
        pilot_ids = []
        cursors ="""),
    ('            targets = spec["token_ids"]',
     '''            targets = spec["token_ids"]
            pilot_ids.append(spec["request_id"])
            if spec["request_id"].startswith("check"):
                __import__("host_tcp").event("before_force",request=spec["request_id"],
                                             token=int(sampled[row].item()))'''),
    ("            cursors[req_id] = position + 1",
     "            cursors[req_id] = position + 1"),
    ("    def _round4_verify_teacher_forcing_inputs(",
     """        if pilot_ids:
            __import__("host_tcp").event("sample_step",step_ns=pilot_step,requests=pilot_ids)

    def _round4_verify_teacher_forcing_inputs(""")])
