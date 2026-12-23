"""Give D the same mixed-prefill graph policy as P in the frozen launcher.

Only the two consumer processes are modified. Never edits site-packages,
the installed launcher, the Store settings or the producer argv.
Run from the private service directory after releasing our D process groups.
"""
import json
import argparse
from pathlib import Path
from hashlib import sha256

LAUNCH='b308da4f386f910aa89a1b7e0684a89a1163bd10760f7f8fd1fc1b4b36047a99'
BASE=dict(cudagraph_mode='FULL_DECODE_ONLY',cudagraph_capture_sizes=[1,2,4,8,16])
MIXED=dict(cudagraph_mode='FULL_AND_PIECEWISE',
           cudagraph_capture_sizes=[1,2,4,8,16,1024,2048,3072,4096])


def mixed_sizes(budget, page_slots,short_slot=False):
    """Two pages plus at most 16 one-position streams. No change to block size."""
    sizes=MIXED['cudagraph_capture_sizes'][:]
    if page_slots:sizes.append(2048+16)
    if short_slot:sizes.append(512)
    if budget>4096:sizes.append(budget)
    return dict(MIXED,cudagraph_capture_sizes=sorted(set(sizes)))


def change(argv, graph, budget=4096):
    i=argv.index('--compilation-config')+1
    assert json.loads(argv[i])==BASE
    j=argv.index('--max-num-batched-tokens')+1
    assert argv[j]=='4096' and budget in (4096,4112)
    out=argv.copy()
    if graph!=BASE:
        out[i]=json.dumps(graph)
    out[j]=str(budget)
    assert all(u==v or k in (i,j) for k,(u,v) in enumerate(zip(out,argv)))
    return out


def run():
    import launch
    p=argparse.ArgumentParser()
    p.add_argument('--decode-only',action='store_true')
    p.add_argument('--page-slots',action='store_true',help='Capture 2048 + 16 positions as a separate graph')
    p.add_argument('--short-slot',action='store_true',help='Add a 512-position mixed input shape')
    p.add_argument('--budget',type=int,choices=[4096,4112],default=4096)
    args=p.parse_args()
    root=Path.cwd()
    assert launch.ROOT==root and Path(launch.__file__).resolve()==root/'launch.py'
    assert sha256((root/'launch.py').read_bytes()).hexdigest()==LAUNCH
    original=launch.spawn

    def start(name,argv,env):
        assert name in ('master','D0','D1')
        if name!='master':
            assert not (args.decode_only and args.page_slots)
            graph=BASE if args.decode_only else mixed_sizes(args.budget,args.page_slots,args.short_slot)
            argv=change(argv,graph,args.budget)
            (root/(name+'.json')).write_text(json.dumps(argv))
        return original(name,argv,env)

    launch.spawn=start
    launch.start('112',['D0','D1'],256)


if __name__=='__main__':
    run()
