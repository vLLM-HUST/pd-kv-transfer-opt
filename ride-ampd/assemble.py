"""Build an isolated RIDE Local installation. No changes to vLLM packages."""
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
BASE=HERE.parent/'ride-ppd'
def build(root):
    pkg=root/'ride_ppd'
    pkg.mkdir(parents=True,exist_ok=True)
    for name in ['__init__','client','common','plugin']:
        (pkg/(name+'.py')).write_bytes((BASE/'ride_ppd'/(name+'.py')).read_bytes().replace(b'\r\n',b'\n'))
    for name in ('install.sh','pyproject.toml'):
        (root/name).write_bytes((BASE/name).read_bytes().replace(b'\r\n',b'\n'))
    for p in HERE.glob('*.py'):
        if p.stem=='assemble':continue
        dest=pkg if p.stem in ('wire','connector','controller','scheduler','policy') else root
        (dest/p.name).write_bytes(p.read_bytes().replace(b'\r\n',b'\n'))
    for name in ('env.sh',):
        (root/name).write_bytes((HERE/name).read_bytes().replace(b'\r\n',b'\n'))
    cfg=json.loads((BASE/'experiment.json').read_bytes())
    cfg.update(model='/data/shared_upload/Qwen2.5-14B-Instruct',alpha=.9,beta=.85,
               w=3,ttft_ms=350,itl_ms=40,window_s=10,route_seed=42,shared_directions=True)
    (root/'experiment.json').write_bytes((json.dumps(cfg,indent=2)+'\n').encode())
    s=(BASE/'services.py').read_text().replace('args = ["vllm", "serve", CFG["model"],',
        'args = ["vllm", "serve", CFG["model"], "--scheduler-cls", "ride_ppd.scheduler.Priority", "--async-scheduling",')
    assert 'ride_ppd.scheduler.Priority' in s
    (root/'services.py').write_bytes(s.encode())
    m=(BASE/'manage.py').read_text().replace('from ride_ppd.policy import digest_table','')
    m=m[:m.index('               modes=')]+'''               modes=["probe","pd","static","ampd"], transport="bidirectional")
    assert not args
    if (ROOT/"model.json").is_file():
        cfg["model_sha256"]=sha256((ROOT/"model.json").read_bytes()).hexdigest()
'''+m[m.index('    f = directory/"config.json"'):]
    (root/'manage.py').write_bytes(m.encode())

if __name__=='__main__':build(Path(sys.argv[1]))
