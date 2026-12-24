"""Save temporary completion lengths and sample flags alongside mirror/*.bin.
Use only after mirror_pack.py. No raw strings or user/session IDs in the sidecar.
Usage: python -B relay_pack.py REDUCED
"""
from pathlib import Path
import sys
import pyarrow.parquet as pq
import numpy as np
import pandas as pd
def main():
    reduced=Path(sys.argv[1])
    cols='primary n week j W new out complete kind last change seg'.split()
    a=pq.read_table(reduced/'chain.parquet',columns=cols,use_threads=False).to_pandas()
    a=a[a.primary & (a.n>1)].copy()
    assert a.week.is_monotonic_increasing and len(a)==1179247
    assert ((a.out>0)&(a.out<=2**31-1)).all()
    a['isuser']=a.kind.eq('user')
    a['mut']=a.change.eq('mutation')
    # Mark the first row of each unbroken segment as cached in both stores.
    # Its cost is excluded, as it is in the previous two-pool audit.
    for w,g in a.groupby('week'):
        z=g[['j','W','new','out','complete','isuser','last','mut']].to_numpy(dtype='<i4')
        z.tofile(reduced/'mirror'/f'out{w:02d}.bin')
    u=a[a.j>0]
    assert len(u)==1160587 and u.out.sum()==538237698 and u.new.sum()==2954690352
    print('provider completions, conditional on recorded lengths only',len(u),u.out.sum())
if __name__=='__main__':main()
