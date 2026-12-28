"""Matched cold full recompute, P->D, D-local append, D->P and P->P."""
import asyncio
import gzip
import json
import random
import sys
from ride_ppd.client import session, start, submit, status
from ride_ppd.common import ROOT


def ids(n, seed):
    rng = random.Random(seed)
    return [rng.randrange(1000, 40000) for _ in range(n)]


async def lane(cli, arm, i, sizes, output):
    hist = []
    rows = []
    for k, (size, local) in enumerate(sizes, 1):
        delta = ids(size, f"input {i} {k}")
        sid = f"session{i}"
        rid = f"{arm}-{i}-{k}"
        rec, answer, times, top = await submit(
            cli, arm, rid, sid, k, hist, delta, output, 3, temp=0, lane=i%2, local=local, audit=True)
        assert rec["ok"]
        ref, ref_answer, _, _ = await submit(
            cli, arm, rid+"ref", rid+"ref", 1, [], hist+delta, output, 3,
            temp=0, lane=i%2, local=True, audit=True)
        assert ref["ok"]
        diff = next((j for j in range(output) if answer[j] != ref_answer[j]), output)
        rows.append(dict(path=rec, ref=ref, local=local, equal_prefix=diff))
        print(rid, len(hist)+size, local, diff, output, flush=True)
        hist += delta+answer
    return rows


async def run(arm, full, long=False):
    from run import logs, gather
    offsets = logs()
    folder = ROOT/"out"/arm
    folder.mkdir(parents=True)
    async with session() as cli:
        await start(cli, arm, "probe", 0)
        if long:
            # Chunked producer; warm D crosses a block boundary. Switch back
            # to P after a local turn, including long cold reference prefills.
            sets = [[(4211, False), (111, True), (513, False)],
                    [(129, False), (4207, True), (11, False)]]
        elif full:
            sets = [[(n, False), (16, True), (120, True), (80, False), (257, False)]
                    for n in (128, 130, 1024, 1101)]
        else:
            sets = [[(128, False), (16, True), (137, False)]]
        rows = await asyncio.gather(*(lane(cli, arm, i, sizes, 32 if full or long else 8) for i, sizes in enumerate(sets)))
        record = dict(pairs=sum(rows, []), status=await status(cli))
        (folder/"probe.json").write_text(json.dumps(record, indent=2))
        with gzip.open(folder/"events.jsonl.gz", "wt") as log:
            for e in gather(offsets,arm):
                log.write(json.dumps(e,separators=(",",":"))+"\n")
        print(record["status"])


if __name__ == "__main__":
    asyncio.run(run(sys.argv[1], "full" in sys.argv, "long" in sys.argv))
