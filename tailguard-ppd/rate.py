"""Change only this run's virtual sender rate, never any OS or device settings.

Run on the P site between complete trials. Caller supplies the expected old
value, and must restore it when leaving the diagnostic. Actual rates are also
checked per request and per TP shard by the offline join.
"""
import argparse
import json
import os
from pathlib import Path
import time


def apply(old,new,label):
    root=Path.cwd().resolve()
    assert root==Path(__file__).resolve().parent
    for role in ('P0','P1'):
        pid=int((root/(role+'.pid')).read_text())
        proc=Path('/proc')/str(pid)
        assert (proc/'cwd').resolve()==root
        args=json.loads((root/(role+'.json')).read_text())
        assert '--kv-transfer-config' in args
        assert json.loads(args[args.index('--kv-transfer-config')+1])['kv_role']=='kv_producer'
    assert (root/'mode').read_text().strip()=='stream'
    assert not (root/'D0.pid').exists()
    rate=root/'rate'
    assert rate.is_file() and not rate.is_symlink() and int(rate.read_text())==old
    assert label.isalnum()
    rec=root/'A'/('rate-'+label+'.json')
    assert not rec.exists()
    start=time.time_ns()
    if old!=new:
        tmp=rate.with_suffix('.pending')
        with tmp.open('x')as f:
            print(new,file=f);f.flush();os.fsync(f.fileno())
        tmp.replace(rate)
    observed=int(rate.read_text())
    receipt=dict(action=label,previous=old,target=new,observed=observed,
                 start_ns=start,verified_ns=time.time_ns(),ranks=4,scope='shared KV payload sender')
    with rec.open('x')as f:
        print(json.dumps(receipt,indent=2),file=f)
    assert observed==new
    print(receipt)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('old',type=int,choices=(0,1,5,10))
    p.add_argument('new',type=int,choices=(0,1,5,10))
    p.add_argument('label')
    a=p.parse_args()
    apply(a.old,a.new,a.label)
