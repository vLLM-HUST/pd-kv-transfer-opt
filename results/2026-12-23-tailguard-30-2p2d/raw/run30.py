import os,subprocess,time,socket
from pathlib import Path
os.chdir(os.environ['ROOT'])
for h,base in [(os.environ["PILOT_P_HOST"],44871),("127.0.0.1",45871)]:
 for port in [base,base+1]:
  for _ in range(900):
   try:
    import urllib.request
    with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(f'http://{h}:{port}/health',timeout=2) as x:
     if x.status==200:break
   except Exception:time.sleep(1)
  else:raise RuntimeError(port)
  print("ready",port,flush=True)
for arm in ['H','B']:
 subprocess.run(['python','-Bu','thirty.py',arm],check=True)