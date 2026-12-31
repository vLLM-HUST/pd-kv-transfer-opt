"""Sensitivity check only. Activate after stopping the main RIDE controller.

The worker processes need no change. Keep the primary implementation and
experiment.json intact. Attest the temporary controller in a separate phase.
"""
from hashlib import sha256
import json
from pathlib import Path
import sys


def last_when_empty(Base):
    class Observed(Base):
        latest=0.
        def observe(self,stamp,duration):
            super().observe(stamp,duration)
            self.latest=duration/1e6

        def read(self,now):
            count,avg=super().read(now)
            return [count,avg if count else self.latest]
    return Observed


def configure(root,enable):
    policy=root/'ride_ppd/policy.py'
    manager=root/'manage.py'
    marker=b'\nfrom boundary import last_when_empty\nWindow=last_when_empty(Window)\n'
    tag=b'    cfg["empty_window"]="latest_observation"\n'
    base=b'    f = directory/"config.json"'
    data=json.loads((root/'platform.json').read_bytes())
    expected=data['source']['ride_ppd/policy.py']
    main=policy.read_bytes().removesuffix(marker)
    manager_code=manager.read_bytes().replace(tag,b'')
    assert sha256(main).hexdigest()==expected and manager_code.count(base)==1
    if enable:
        manager_code=manager_code.replace(base,tag+base)
        main+=marker
    policy.write_bytes(main)
    manager.write_bytes(manager_code)
    return sha256(main).hexdigest()


if __name__=='__main__':
    assert sys.argv[1] in ('on','off')
    print(configure(Path(__file__).resolve().parent,sys.argv[1]=='on'))
