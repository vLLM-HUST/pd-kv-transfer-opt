"""Feature adapter around freelulul/vllm-ppd's unmodified decision engine."""
import os
from pathlib import Path
import time

try:
    from upstream.ppd_decision_engine import (
        PPDDecisionEngine, classify_workload, classify_context_length, find_nearest_qps)
except ModuleNotFoundError:
    from ppd_decision_engine import (
        PPDDecisionEngine, classify_workload, classify_context_length, find_nearest_qps)


def common(a, b):
    return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))


def features(x, previous, output):
    """previous is the exact input + completed output of the preceding turn."""
    shared = common(previous, x)
    raw = " ".join(str(t) for t in x)
    # Exact fallback of comprehensive_proxy.py:291-311 for integer prompts.
    assert "User:" not in raw
    approx = len(raw) // 4
    import hashlib
    return dict(append=len(x)-shared, context=shared, input=len(x), output=len(output),
                edited=len(previous)-shared, raw_input=min(256,approx),
                raw_context=max(0, approx-256),
                raw_key=hashlib.sha256(raw[:200].encode()).hexdigest()[:16])


class Route:
    def __init__(self, mode, directory, wt=1., wp=1., output_hint=0, threshold=512):
        self.mode = mode
        self.threshold = threshold
        self.output_hint = output_hint
        self.wt, self.wp = wt, wp
        self.calls = 0
        self.ready = {}
        if self.mode in ('dynamic','literal','paper','aligned'):
            os.environ['PPD_BYPASS_THRESHOLD'] = str(threshold)
            self.engine = PPDDecisionEngine(str(directory), base_config="2P_2D",
                                             w_ttft=wt, w_tpot=wp)
        self.start = time.time_ns()

    def decide(self, r, d, k):
        now = time.time_ns()
        q = self.calls / max(1., (now-self.start)/1e9)
        self.calls += 1
        ni = r['append']
        nc = r['context']
        no = self.output_hint or r['output']
        if self.mode == 'literal':
            ni, nc = r['raw_input'], r['raw_context']
        elif self.mode == 'aligned':
            nc = min(r['input']-1, nc)//2048*2048
            ni = r['input']-nc
        meta = dict(qps=q, ordinal=self.calls, when=now, ni=ni, nc=nc, no=no)
        if self.mode in ('dynamic','literal','paper','aligned'):
            local = self.engine.should_use_ppd(k+1, ni, no, q, nc)
            ctx = classify_context_length(nc)
            work = classify_workload(ni,no)
            q0 = find_nearest_qps(q)
            extrap = ctx == "huge"
            observed = self.engine.performance_data.get(('large' if extrap else ctx, work, q0))
            meta.update(ctx=ctx, work=work, qbin=q0)
            if not k:
                why = 'first'
            elif ni < self.threshold:
                why = 'bypass'
            elif observed is None:
                why = 'missing'
            else:
                why = 'large_for_huge' if extrap else 'lookup'
                meta.update(table=observed)
        elif self.mode in ('pd','static'):
            local = k > 0 and self.mode == 'static'
            why = 'first' if not k else self.mode
        else:
            raise ValueError(self.mode)
        assert k or not local
        return dict(local=local, why=why, **meta)
