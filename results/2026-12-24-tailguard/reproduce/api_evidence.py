"""Optional upstream source verification. Reads only source digests and config fields.
python -B api_evidence.py PILOT OUT --check-web
No code is imported from the remote project. Distinguish matching filenames
from matching measured file hashes.
"""
from pathlib import Path
import sys,json,hashlib,time
from audit import write
PINS=[
 [
  "vllm-project/vllm-ascend/74f0c0a272376412b51e1c1864803d5f3a0f1b5f/vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake_connector.py",
  "active_connector_before_patch_sha256",
  "7c9fda84179834ce2726b8fc467b7e7b9f5d9e93"
 ],
 [
  "vllm-project/vllm-ascend/74f0c0a272376412b51e1c1864803d5f3a0f1b5f/vllm_ascend/worker/model_runner_v1.py",
  "runner_sha256",
  "7a925d23de2140188b45a0f99c521246b31dae90"
 ],
 [
  "vllm-project/vllm-ascend/74f0c0a272376412b51e1c1864803d5f3a0f1b5f/vllm_ascend/worker/hybrid_cache.py",
  "",
  "c3895134b8c1a8903d8fc3231eb1a5f8cedad90c"
 ],
 [
  "vllm-project/vllm/a67f6a5dda6e6b81eb42d0ef82c7fca864ca969f/vllm/v1/worker/gpu_model_runner.py",
  "gpu_runner_sha256",
  "6d35dc73ca0ef424dda7a3b40d057d4b40d72a4d"
 ],
 [
  "vllm-project/vllm/a67f6a5dda6e6b81eb42d0ef82c7fca864ca969f/vllm/entrypoints/openai/completion/protocol.py",
  "completion_protocol_sha256",
  "b8d66925c0132bb1404a41c82eb3f9bf9ad91897"
 ],
 [
  "vllm-project/vllm/a67f6a5dda6e6b81eb42d0ef82c7fca864ca969f/vllm/entrypoints/openai/completion/serving.py",
  "",
  "2fa01478cee60ad7a1d2307b769c136c70fe0f32"
 ],
 [
  "vllm-project/vllm/a67f6a5dda6e6b81eb42d0ef82c7fca864ca969f/vllm/v1/engine/output_processor.py",
  "",
  "419e3aa8e99d460c7467ce0c8a095b66a492b367"
 ]
]
def main(base,out):
    import requests
    config=json.loads((base/'environment.json').read_bytes())['both']
    rows=[]
    for path,field,blob in PINS:
        url='https://raw.githubusercontent.com/'+path
        for k in range(4):
            try:
                r=requests.get(url,timeout=(8,35))
                r.raise_for_status()
                data=r.content
                objectid=hashlib.sha1(b'blob '+str(len(data)).encode()+b'\0'+data).hexdigest()
                assert objectid==blob
                break
            except (requests.RequestException,AssertionError):
                if k==3:raise
                time.sleep(2**k)
        digest=hashlib.sha256(data).hexdigest()
        rows.append(dict(url=url,git_blob=objectid,sha256=digest,source_bytes=len(data),recorded_field=field,
                measured=config.get(field,''),status=('equal' if digest==config[field] else 'DIFFERENT') if field else 'not_recorded'))
    write(rows,out,'upstream_pilot')
    for row in rows:print(row['recorded_field'],row['status'],row['sha256'])
if __name__=='__main__':
    if '--check-web' not in sys.argv:raise SystemExit('State --check-web to retrieve seven pinned public source files.')
    main(*map(Path,sys.argv[1:3]))
