"""Paper Algorithm 1. Use the original engine with its optional bypass off."""
from collections import Counter
import hashlib
import os
from pathlib import Path
from ppd.optimizer import ppd_decision_engine as up


def digest_table(path):
    h = hashlib.sha256()
    for f in sorted(Path(path).glob("*/*.json")):
        h.update(f.name.encode())
        h.update(f.read_bytes())
    return h.hexdigest()


class MissingCell(RuntimeError):
    def __init__(self,key):
        super().__init__(f"Unmeasured cell {key}")
        self.key=key


class Policy:
    def __init__(self, cfg):
        self.cfg = cfg
        self.engine = None
        if "table" in cfg:
            assert digest_table(cfg["table"]) == cfg["table_sha256"]
            self.engine = up.PPDDecisionEngine(cfg["table"], base_config="2P_2D",
                                              w_ttft=1., w_tpot=1.)
            if "subset" in cfg:
                measured={tuple(k) for k in cfg["subset"]}
                if not measured or set(self.engine.performance_data)!=measured:
                    raise RuntimeError("Mismatch in the named subset of paired endpoints")
                # The released engine fills absent cells with defaults. Drop them
                # and refuse to serve any follow-up outside this measured subset.
                self.engine.lookup_table={k:self.engine.lookup_table[k] for k in measured}
            elif len(self.engine.performance_data) != 180:
                raise RuntimeError("Require both measured endpoints at every cell")
        self.start("none", "pd", 0)

    def start(self, arm, mode, origin):
        if mode in ("dynamic", "source"):
            if not self.engine:
                raise ValueError("no profile")
        # PPD's released engine reads the switch on every call.
        os.environ["PPD_BYPASS_THRESHOLD"] = "512" if mode == "source" else "0"
        self.arm, self.mode, self.origin = arm, mode, origin
        self.sessions = {}
        self.actions = Counter()

    def choose(self, x, stamp):
        # Single event loop: no await between lookup, decision, and update.
        sid, n, y = x["sid"], x["n"], x["y"]
        old = self.sessions.get(sid)
        if old and stamp - old[-1] <= 3600_000_000_000:
            turn, ctx, idx, _ = old
        else:
            turn, ctx, idx = 0, 0, hash(sid) % 2
        assert x["turn"] == turn+1 and ctx == x["history"] and n > ctx
        # Same P/D affinity and offered-request QPS estimator as the proxy.
        count = sum(self.actions.values())
        q = count / max(1, (stamp-self.origin)/1e9)
        self.sessions[sid] = (turn+1, n+y, idx, stamp)
        info = dict(turn=turn+1, ctx=ctx, added=n-ctx, target=y, count=count, qps=q)
        if self.mode == "probe":
            idx, local, rule = x["lane"], x["local"], "diagnostic"
        elif self.mode in ("pd", "static"):
            local = self.mode == "static" and turn > 0
            rule = self.mode if turn else "first"
        elif self.mode in ("dynamic", "source"):
            if turn and "subset" in self.cfg:
                size = up.classify_context_length(ctx)
                key = ("large" if size=="huge" else size, up.classify_workload(n-ctx,y),
                       up.find_nearest_qps(q))
                if key not in self.engine.performance_data:
                    raise MissingCell(key)
            local = self.engine.should_use_ppd(turn+1, n-ctx, y, q, ctx)
            rule = "first"
            if turn:
                size = up.classify_context_length(ctx)
                kind = up.classify_workload(n-ctx, y)
                key = ("large" if size == "huge" else size, kind, up.find_nearest_qps(q))
                score = self.engine.performance_data[key]["score"]
                rule = "borrow" if size == "huge" else "lookup"
                if score == float("inf"):
                    rule = "pd_failure"
                if self.mode == "source" and n-ctx < 512:
                    rule = "bypass"
                else:
                    assert local == (score > 0)
                info.update(key=key, size=size, score=score if score != float("inf") else None,
                            default512=bool(n-ctx < 512 or score > 0))
        else:
            raise ValueError(self.mode)
        self.actions[rule, local] += 1
        return dict(**info, lane=idx, local=local, rule=rule)
