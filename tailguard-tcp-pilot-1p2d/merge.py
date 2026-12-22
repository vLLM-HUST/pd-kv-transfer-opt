"""Verify per-host exports before combining the two role logs."""
from pathlib import Path
import hashlib
import shutil
import sys

def merge(base, arm, directory=Path(__file__).resolve().parent):
    assert arm in ("A","B")
    target = directory/arm
    target.mkdir(exist_ok=True)
    seen = set()
    for node, role in [(112,"D"),(180,"P")]:
        root = base/f"{arm}{node}"/arm/"export"
        manifest = root/f"{role}.sha256"
        files = {}
        for line in manifest.read_text().splitlines():
            digest, name = line.split()
            assert name not in seen and Path(name).name == name
            seen.add(name)
            files[name] = digest
        assert files.keys()=={p.name for p in root.glob("*.gz")}
        for name, digest in files.items():
            assert hashlib.sha256((root/name).read_bytes()).hexdigest()==digest
            shutil.copyfile(root/name,target/name)
        shutil.copyfile(manifest,target/manifest.name)
    assert seen=={p.name for p in target.glob("*.gz")}
    print(arm,len(seen),sum((target/name).stat().st_size for name in seen))

if __name__=="__main__":
    merge(Path(sys.argv[1]),sys.argv[2])
