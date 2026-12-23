"""Give D the same mixed-prefill graph policy as P in the frozen launcher.

Only the two consumer processes are modified. Never edits site-packages,
the installed launcher, the Store settings or the producer argv.
Run from the private service directory after releasing our D process groups.
"""
import json
from pathlib import Path
from hashlib import sha256

LAUNCH='b308da4f386f910aa89a1b7e0684a89a1163bd10760f7f8fd1fc1b4b36047a99'
BASE=dict(cudagraph_mode='FULL_DECODE_ONLY',cudagraph_capture_sizes=[1,2,4,8,16])
MIXED=dict(cudagraph_mode='FULL_AND_PIECEWISE',
           cudagraph_capture_sizes=[1,2,4,8,16,1024,2048,3072,4096])


def change(argv, graph):
    i=argv.index('--compilation-config')+1
    assert json.loads(argv[i])==BASE
    assert argv[argv.index('--max-num-batched-tokens')+1]=='4096'
    out=argv.copy()
    out[i]=json.dumps(graph)
    assert [j for j in range(len(out)) if argv[j]!=out[j]]==[i]
    return out


def run():
    import launch
    root=Path.cwd()
    assert launch.ROOT==root and Path(launch.__file__).resolve()==root/'launch.py'
    assert sha256((root/'launch.py').read_bytes()).hexdigest()==LAUNCH
    original=launch.spawn

    def start(name,argv,env):
        assert name in ('master','D0','D1')
        if name!='master':
            argv=change(argv,MIXED)
            (root/(name+'.json')).write_text(json.dumps(argv))
        return original(name,argv,env)

    launch.spawn=start
    launch.start('112',['D0','D1'],256)


if __name__=='__main__':
    run()
