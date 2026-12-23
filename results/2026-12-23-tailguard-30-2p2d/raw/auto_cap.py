import time,subprocess
from pathlib import Path
while True:
 count=sum(1 for f in Path(".").glob("events-*.jsonl") for l in f.open() if '"queued_ns"' in l)
 if count>=520:break
 time.sleep(2)
subprocess.run(["python3","-B","gate.py","520"],check=True)
Path("A/cap_ok").touch()