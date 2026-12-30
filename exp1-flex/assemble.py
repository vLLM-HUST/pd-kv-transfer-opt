"""Assemble a private runtime from the checked-in RIDE baseline plus EXP1."""
import json
import sys
from pathlib import Path

HERE=Path(__file__).resolve().parent
OLD=HERE.parent/"ride-ppd"


def assemble(root):
    pkg=root/"ride_ppd"
    pkg.mkdir(parents=True,exist_ok=True)
    for name in ["ride_ppd/"+x+".py" for x in ["__init__","common","plugin","wire","client"]]+["pyproject.toml","services.py","install.sh"]:
        (root/name).write_bytes((OLD/name).read_bytes())
    cfg=json.loads((OLD/"experiment.json").read_bytes())
    cfg.update(model="/data/shared_upload/Qwen2.5-14B-Instruct",cutoff=512,
               extend=3072,extended_sessions=25,trace_seed=42,contexts_sha256="b72e230cd104b12319eeefef02d6a58ad6e1632c42167442a67338efa55add2c")
    (root/"experiment.json").write_text(json.dumps(cfg,indent=2)+"\n")
    for name in ("controller","connector","policy","recovery"):
        (pkg/(name+".py")).write_bytes((HERE/(name+".py")).read_bytes())
    for p in HERE.glob("*.py"):
        if p.stem in ("campaign","capture","probe","receipt","verify","work"):
            (root/p.name).write_bytes(p.read_bytes())
    (root/"env.sh").write_bytes((HERE/"env.sh").read_bytes())
    manage=(OLD/"manage.py").read_text().replace("from ride_ppd.policy import digest_table","")
    manage=manage[:manage.index("               modes=")]+'               modes=list("ABCDE")+["probe"],transport="resident_suffix")\n    assert not args\n'+manage[manage.index('    f = directory/"config.json"'):]
    (root/"manage.py").write_text(manage)


if __name__=="__main__":
    assemble(Path(sys.argv[1]))
