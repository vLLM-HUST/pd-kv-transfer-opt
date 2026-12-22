"""Check forced token feedback, pre-force greedy outputs, and TP coverage."""
from pathlib import Path
import json
import sys
from collections import defaultdict

def verify(folder):
    events = []
    for path in folder.glob("events-*.jsonl"):
        events.extend(json.loads(line) for line in path.open())
    captures = defaultdict(list)
    receipts = defaultdict(list)
    restored = []
    for e in sorted(events,key=lambda x:x["ts_ns"]):
        if e["event"]=="before_force":
            captures[e["request"]].append(e["token"])
        if e["event"]=="received":
            receipts[e["request"]].append(e)
        if e["event"]=="restored":
            restored.append(e)
    comparison = {(r["turn"],r["mode"]):r["top"] for r in map(json.loads,(folder/"compare.jsonl").open())}
    checks = list(map(json.loads,(folder/"feedback.jsonl").open())) if (folder/"feedback.jsonl").exists() else []
    for f in folder.glob("D?.log"):
        for line in f.open(errors="replace"):
            if "ROUND4_TF_INPUT_CHECK {" in line:
                checks.append(json.loads(line.split("ROUND4_TF_INPUT_CHECK ")[1]))
    for t,n in ((3,47),(4,46)):
        streamed = captures[f"check-{t}"]
        full = captures[f"check-ref-{t}"]
        print(t,len(streamed),len(full),sum(x!=y for x,y in zip(streamed,full)))
        assert len(streamed)==len(full)==n*2
        assert streamed[::2]==streamed[1::2] and full[::2]==full[1::2]
        assert streamed[2:]==full[2:]
        if streamed[0]!=full[0]:
            tcp = comparison[t,"tcp"]
            assert tcp[f"token_id:{streamed[0]}"]==tcp[f"token_id:{full[0]}"]==max(tcp.values())
            print("first position differs, both tied on TCP path")
        records = [r for r in checks if r["request_id"]==f"check-{t}"]
        assert records and all(r["input_tokens_checked"]==n-1 and not r["input_token_mismatches"] for r in records)
    first = sorted(receipts,key=lambda rid:receipts[rid][0]["ts_ns"])[:2]
    receipts = {rid:receipts[rid] for rid in first}
    restored = [r for r in restored if r["request"] in first]
    assert len(receipts)==2
    for rid,rows in receipts.items():
        assert sorted(r["rank"] for r in rows)==[0,1]
        print(rid,{k:sum(x[k] for x in rows) for k in ("attention","conv","recurrent")})
    assert all(r["hits"]>0 for r in restored if r["instance"]=="D1")
    assert len([r for r in restored if r["instance"]=="D1"])==2
    print("smoke passed")

if __name__ == "__main__":
    verify(Path(sys.argv[1]))
