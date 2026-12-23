"""Optional fetch of the public AgentX v7 Weka traces to private scratch.
Use: python -B weka_fetch.py SCRATCH. No raw rows in publication.
"""
from pathlib import Path
import sys, hashlib, time, requests
repo='semianalysisai/cc-traces-weka-062126'
sha='23f152f6f0f9399a85901b89a6458def0ef16729'
url=f'https://huggingface.co/datasets/{repo}/resolve/{sha}/traces.jsonl'
size=1847151435
expected='29b6a19e751ff5230771519aab755f80a0f43a4ba9cf96b72d3a6a437ec99276'
def verified(p):
    if not p.exists() or p.stat().st_size!=size:return False
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()==expected
def fetch(root):
    root.mkdir(exist_ok=True,parents=True)
    p=root/'weka_v7.jsonl'
    if p.exists():
        if verified(p):return p
        raise ValueError('check existing file before replacing')
    part=p.with_suffix('.part')
    for k in range(5):
        start=part.stat().st_size if part.exists() else 0
        if start==size:break
        try:
            with requests.get(url,headers={'Range':f'bytes={start}-'} if start else {},stream=True,timeout=(20,75)) as r:
                if r.status_code not in (200,206):raise IOError(str(r.status_code))
                if r.status_code==206:assert r.headers['Content-Range'].startswith(f'bytes {start}-')
                with part.open('ab' if r.status_code==206 else 'wb') as f:
                    for chunk in r.iter_content(2**20):f.write(chunk)
            print('size',part.stat().st_size,flush=True)
        except (IOError,requests.RequestException) as e:
            print(k,type(e).__name__,flush=True);time.sleep(2+k)
    assert verified(part)
    part.rename(p);return p
if __name__=='__main__':print(fetch(Path(sys.argv[1])))
