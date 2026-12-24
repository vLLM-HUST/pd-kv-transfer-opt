"""Stop only private launcher process groups under this run directory."""
from pathlib import Path
import os
import signal
import time

root = Path(__file__).resolve().parent
groups = []
for name in ("D1","D0","P0","master"):
    path = root / (name+".pid")
    if not path.exists():
        continue
    pg = int(path.read_text())
    if pg < 2:
        raise ValueError(pg)
    groups.append(pg)


def running(pg):
    found = []
    for d in Path("/proc").glob("[0-9]*"):
        try:
            pid = int(d.name)
            if os.getpgid(pid) != pg or not (d/"cwd").exists():
                continue
            if (d/"cwd").resolve() != root:
                raise RuntimeError("foreign cwd in process group")
            found.append(pid)
        except (FileNotFoundError,ProcessLookupError):
            pass
    return found


for sig in (signal.SIGTERM,signal.SIGKILL):
    for pg in groups:
        if running(pg):
            os.killpg(pg,sig)
    for _ in range(12):
        if not any(running(pg) for pg in groups):
            break
        time.sleep(1)
if any(running(pg) for pg in groups):
    raise RuntimeError("group still active")
for name in ("D1","D0","P0","master"):
    (root/(name+".pid")).unlink(missing_ok=True)
print("released",groups)
