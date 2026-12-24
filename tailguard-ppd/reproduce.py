"""Rebuild every CPU table, reusing each batch join in RAM for this process."""
from functools import cache
from pathlib import Path
import contextlib
import os
import runpy
import sys


def main():
    import evidence
    if not __debug__:raise RuntimeError("Integrity checks require assertions")
    modules=('analyze','mechanism','externality','streams','packing','timing',
             'verify_restore','verify_boundary','verify_batches','replicas','starvation','chains','audit_checkpoint','session_audit','session_metrics','session_compare')
    evidence.load=cache(evidence.load)
    with open(os.devnull,'w') as sink:
        for mod in modules:
            with contextlib.redirect_stdout(sink):
                runpy.run_path(str(Path(__file__).with_name(mod+'.py')),run_name='__main__')
            print(mod,'OK',flush=True)
    print(evidence.load.cache_info())


if __name__=='__main__':
    main()
