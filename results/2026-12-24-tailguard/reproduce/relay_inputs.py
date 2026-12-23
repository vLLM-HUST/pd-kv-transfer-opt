"""Create prefix paths without storing any text. These files are scratch only.
python -B relay_inputs.py SCRATCH OUT [--weka]
Each run key denotes a node of a radix tree. Weka uses trace-local IDs,
so the tree is rekeyed for each segment. SWE uses only a pairwise LCP matrix.
"""
from pathlib import Path
from bisect import bisect_left
import json,struct,sys
from collections import defaultdict
from itertools import groupby
import pandas as pd
import placement as pl
from relay_return import inputs
from weka_audit import segments,match,Tree
import weka_fetch
import numpy as np
import array
from array import array

def paths(lens,nearest):
    # A branch shares the prefix with the nearest previous string. Each
    # compressed edge has a unique ID. Prefixes that end in the middle
    # of an edge retain that edge's ID with a shorter valid length.
    keys=0;output=[]
    for i,(w,(j,h)) in enumerate(zip(lens,nearest)):
        assert 0<=h<=w and (0<=j<i or not h)
        path=[];left=h
        if left:
            for idx,n in output[j]:
                if left>0:
                    path.append((idx,min(left,n)))
                    left-=min(left,n)
                else:break
            assert left==0
        if w>h:
            path.append((keys,w-h));keys+=1
        assert sum(n for _,n in path)==w and w>0
        output.append(path)
    return output,keys

def overlap(a,b):
    h=0
    for (i,n),(j,m) in zip(a,b):
        if i!=j:break
        h+=min(n,m)
        if n!=m:break
    return h

class Out:
    def __init__(self,fp):
        self.f=fp.open('wb');self.f.write(b'TGCD1')
        self.keys=self.n=self.chains=self.fresh=self.output=0
    def add(self,lens,outs,nbr,path,typ,complete,mono):
        for i,((j,h),x,y,r) in enumerate(zip(nbr,lens,outs,path)):
            if not i:assert h==0
            meta=(self.chains,i,x,x-h,int(y),int(typ),int(complete),int(mono),len(r))
            self.f.write(struct.pack('<9i',*meta))
            buf=[z for ix,w in r for z in (self.keys+ix,w)]
            self.f.write(struct.pack('<%si'%len(buf),*buf))
            if i:self.n+=1;self.fresh+=x-h;self.output+=int(y)
        self.keys+=max(i for r in path for i,_ in r)+1
        self.chains+=1
    def end(self):
        self.f.close()
        print(self.f.name,self.chains,self.n,self.fresh,self.output,flush=True)
def swe(work,out):
    for name,data,obs in inputs(out):
        stream=Out(work/(name+'.rad'))
        for g in data.values():
            lens=[g[0].base]+[q.row.W for q in g]
            outs=[0]+[q.row.target_tokens for q in g]
            nbr=[(0,0)]+[max(enumerate(q.cuts),key=lambda t:t[1]) for q in g]
            p,n=paths(lens,nbr)
            for i,q in enumerate(g,1):
                for j in range(i):assert overlap(p[i],p[j])==q.cuts[j]
            stream.add(lens,outs,nbr,p,True,True,all(q.row.stable for q in g))
        stream.end()
def weka(work,src,out):
    path=src/'weka_v7.jsonl'
    assert weka_fetch.verified(path)
    streams={w:Out(work/('weka'+w+'.rad')) for w in ['main','sub']}
    timing=[]
    with path.open('rb') as f:
        for sid,line in enumerate(f,1):
            item=json.loads(line)
            groups=[[u for u in item['requests'] if 'hash_ids' in u]]
            groups.extend(u['requests'] for u in item['requests'] if 'requests' in u)
            for ii,z in enumerate(groups):
                who='main' if not ii else 'sub'
                for r in z:
                    r['b']=np.asarray(r.pop('hash_ids'),dtype='<u4').tobytes()
                for g in segments(z,'strict'):
                    if len(g)<2:continue
                    b=[u['b'] for u in g];lens=[u['in'] for u in g];outs=[u['out'] for u in g]
                    nbr=[];a=[]
                    for j,x in enumerate(b):
                        k=bisect_left(a,(x,-1))
                        inds=[i for _,i in a[max(k-1,0):k+1]]
                        pair=max(((i,match(x,b[i])) for i in inds),default=(0,0),key=lambda p:p[1])
                        a.insert(k,(x,j));nbr.append(pair)
                    p,n=paths(lens,nbr)
                    if sid%29==1 and ii<=3:
                        for i in range(min(30,len(g))):
                            for j in range(i):assert overlap(p[i],p[j])==match(b[i],b[j])
                    future=Tree()
                    later=[future.probe(x,True) for x in reversed(b)][::-1]
                    for j in range(1,len(g)):
                        u=g[j];last=j==len(g)-1
                        dur=round(u['api_time']*1000)
                        nxt=-1 if last else round(g[j+1]['t']*1000)-round(u['t']*1000)-dur
                        assert nxt>=0 or last
                        timing.append((who,sid,streams[who].chains,j,len(g),lens[j],lens[j]-nbr[j][1],
                           outs[j],dur,nxt,later[j],0 if last else match(b[j],b[j+1])))
                    streams[who].add(lens,outs,nbr,p,min(lens)>=8192,len(g)==len(z),
                                         all(overlap(p[j],p[j-1])==lens[j-1] for j in range(1,len(g))))
    timeline=pd.DataFrame(timing,columns='who session seg j n W new out duration next_gap later next1'.split())
    timeline.to_parquet(work/'weka_clock.parquet',index=False)
    checks=pd.read_csv(out/'weka_groups.csv').query("style=='strict' and by=='all'").set_index('who')
    for w,s in streams.items():
        s.end();a=checks.loc[w]
        assert (s.n,s.fresh,s.output)==(a.n,a.new,a.output)

def main():
    root,out=map(Path,sys.argv[1:3])
    work=root/'relay';work.mkdir(exist_ok=True,parents=True)
    swe(work,out)
    if '--weka' in sys.argv:weka(work,root/'weka',out)
if __name__=='__main__':main()
