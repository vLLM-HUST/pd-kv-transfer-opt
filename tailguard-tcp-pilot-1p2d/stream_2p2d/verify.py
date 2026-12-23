"""Check four full replays against the original 200 calls and rebuild tables."""
import filecmp
import hashlib
import json
from pathlib import Path
import sys
import tempfile

import analyze
import critical
import demand
import install


def tables(root, dest, arms):
    analyze.main(root, dest, arms)
    c, events = analyze.load(root)
    plans = {a: {v["id"]:v for v in analyze.rows(root / (a+".csv"))} for a in arms}
    analyze.write(dest / "critical.csv", [critical.summarize(c, events, a, plans[a]) for a in arms])
    return {a: {i[2:]:v for i,v in plans[a].items()} for a in arms}


def compare(root):
    with tempfile.TemporaryDirectory() as tmp:
        generated = Path(tmp)/"connector"
        install.install(generated)
        hashes = json.loads((root/"source-hashes.json").read_text())
        for f in generated.iterdir():
            assert hashlib.sha256(f.read_bytes()).hexdigest() == hashes[f.name], f
        study = Path(__file__).with_name("study.py").read_bytes().replace(b"\r\n", b"\n")
        assert hashlib.sha256(study).hexdigest() == hashes["study2.py"]
        old, new = Path(tmp)/"baseline", Path(tmp)/"study"
        before = tables(root/"prior-events", old, "HL")
        after = tables(root/"events", new, "XCTSHBRU")
        demand.build(root/"prior-events", old, "H")
        demand.build(root/"events", new, "HU")
        for folder in [old, new]:
            for file in folder.iterdir():
                assert filecmp.cmp(file, root/folder.name/file.name, shallow=False), file
        previous = {r["id"][2:]:r for r in analyze.rows(old/"requests.csv") if r["id"].startswith("H-")}
        current = analyze.rows(new/"requests.csv")
        cols = ("lane", "turn", "decode", "input", "output", "gap", "original", "target")
        for a in "HBRU":
            assert before["H"].keys() == after[a].keys()
            for i, r in after[a].items():
                assert all(r[k] == before["H"][i][k] for k in cols)
                if a == "H":
                    assert r["sent"] == before["H"][i]["sent"]
            group = {r["id"][2:]:r for r in current if r["id"].startswith(a+"-")}
            assert group.keys() == previous.keys()
            changes = {
                k: sum(r[k] != previous[i][k] for i, r in group.items())
                for k in ("bytes", "tokens", "p_actual", "d_hbm", "d_local_blocks")}
            print(a, "changes from previous H", changes)
            assert not any(changes.values())
        for a in "TS":
            for i, r in after[a].items():
                assert all(r[k] == after["X"][i][k] for k in cols)
        for label in ("baseline", "study"):
            data = json.loads((root/label/"summary.json").read_text())
            for r in data:
                if r["arm"] == "C":
                    continue
                print(label, r["arm"], "token/s, ready per D, demand Gbps, RX %", *(
                    round(v, 3) for v in (r["tps"], (r["D0_ready"]+r["D1_ready"])/2,
                                          r["demand"], 100*r["active"]/r["seconds"])))
    print("Recomputed all published tables")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    root = Path(sys.argv[1])
    if (root/"SHA256SUMS").exists():
        for line in (root/"SHA256SUMS").read_text().splitlines():
            h, file = line.split("  ", 1)
            assert hashlib.sha256((root/file).read_bytes()).hexdigest() == h, file
    compare(root)
