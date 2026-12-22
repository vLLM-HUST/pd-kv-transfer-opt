"""Keep Ascend recompute scheduling. No partial-tail producer offloads on D."""
from pathlib import Path
from patch import change
import sys

base = Path(sys.argv[1])
path = base/"vllm_ascend/core/recompute_scheduler.py"
if "partial_tail_offloads:" not in (base/"vllm/v1/core/sched/output.py").read_text():
    change(path,[
        ("        scheduler_output = RecomputeSchedulerOutput(",
         """        if pending_partial_tail_offloads:
            raise RuntimeError("this D engine cannot carry producer partial tail offloads")
        scheduler_output = RecomputeSchedulerOutput("""),
        ("            partial_tail_offloads=pending_partial_tail_offloads,","")])
change(path,[("        return scheduler_output\n",
              """        if num_scheduled_tokens or self.waiting or self.skipped_waiting or self.running:
            stamp = __import__("time").monotonic()
            if num_scheduled_tokens or stamp - getattr(self, "_pilot_last", 0) >= .05:
                self._pilot_last = stamp
                __import__("host_tcp").event("schedule", scheduled=num_scheduled_tokens,
                    waiting={r.request_id:r.status.name for r in (*self.waiting,*self.skipped_waiting)},
                    running=[r.request_id for r in self.running])
        return scheduler_output
""")])
