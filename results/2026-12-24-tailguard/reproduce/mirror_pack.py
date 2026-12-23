"""Make a *temporary*, weekly integer-only event stream from the public inputs.
No identities or strings. Run keys are meaningful within one continuous chain only.
This is an input cache for mirror.cpp, not for distribution.
"""
from pathlib import Path
import sys,io,json,struct
import numpy as np
import pyarrow.parquet as pq
from free_chain import read,segments,files,look,put,adjacent
from collections import Counter

def main():
    root,out=map(Path,sys.argv[1:3])
    labels=files(out/'free_shards.csv')
    clock=np.load(root/'start_offsets.npy',allow_pickle=False)
    target=root/'mirror';target.mkdir(exist_ok=True)
    check=pq.read_table(root/'chain.parquet',columns=['primary','n','new','j','week','extra512','extra2048','extra8192','seg','exact_extension'],use_threads=False).to_pandas()
    check=check[check.primary & (check.n>1)].copy()
    check['mono']=check.groupby('seg').exact_extension.transform('sum')==check.n-1
    fields=check[['week','j','new','extra512','extra2048','extra8192','mono']].to_numpy(dtype=np.int32)
    del check
    idx=n=0;tot=Counter();now=-1;f=None
    for raw_id,wk,fidx,obj in read(root,labels):
        if obj['depth']:continue
        start=int(clock[idx]);idx+=1
        if wk!=now:
            if f:
                print('packed',now,s,k,count,flush=True);f.close()
            f=(target/f'{wk:02d}.bin').open('wb',buffering=1024*1024)
            f.write(b'TGMR2');parts={};s=k=count=0;now=wk
        for g in segments(obj['items']):
            if len(g)<2:continue
            p=(g[0]['model'],g[0]['provider'])
            part=parts.setdefault(p,len(parts))
            typical=max(sum(u['r'][1::2]) for u in g)<=16384 and obj['harness']!='eval:swe-bench'
            keys={};d_all={}
            for j,u in enumerate(g):
                z=fields[n]
                assert z[0]==wk and z[1]==j
                t=start+u['start'];end=start+u['end']
                r=u['r'];v=[];pos=0
                for x in range(0,len(r),2):
                    key=(pos,r[x])
                    if key not in keys:keys[key]=k;k+=1
                    v.extend((keys[key],r[x+1]))
                    pos+=r[x+1]
                assert (pos-look(d_all,r))*16==z[2]
                put(d_all,r)
                meta=(s,j,part,int(typical),int(z[6]),pos*16,int(z[2]),int(z[3]),int(z[4]),int(z[5]),len(v)//2)
                f.write(struct.pack('<qq11i',t,end,*meta));f.write(struct.pack('<%si'%len(v),*v))
                n+=1;count+=1
            s+=1
    if f:
        print('packed',now,s,k,count);f.close()
    print(idx,n,len(fields))
    assert idx==len(clock) and n==len(fields)==1160587+18660
if __name__=='__main__':main()