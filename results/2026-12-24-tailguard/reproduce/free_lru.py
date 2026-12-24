"""Capacity-controlled, prefix-valid LRU, driven by the published FreeInference request order.
Each segment has disjoint block identities, no cross-session reuse. All units are 16-token blocks.
Compare a recurrence with no cross-site cache touches to refreshing already matching P prefixes.
"""
from collections import OrderedDict,defaultdict,Counter
from pathlib import Path
from itertools import groupby
import sys,json,math,random
import numpy as np
import pandas as pd
from free_chain import read,segments,files,adjacent,encode
from audit import write
CAPS=(1,2,4,8,16,32,64)
LIMITS=(512,2048)
class PrefixLRU:
    """Order an access leaf to root, so that the least recent blocks can leave without a gap.
    Each stack record represents one disjoint interval on a session's compressed block path.
    Renewing a matching prefix never inserts missing blocks, nor does it transfer their contents.
    """
    def __init__(self,cap):
        self.cap=cap;self.live=0;self.by={};self.all=OrderedDict();self.tick=0
    def drop(self,ident,idx):
        z=self.by[ident]
        del z[idx]
        if not z:del self.by[ident]
    def use(self,ident,path,W,retain=True):
        z=self.by.get(ident)
        hit=0
        if z:
            for idx,(s,q,lo,hi) in list(z.items()):
                L=adjacent(path,q)
                length=min(hi,L)-lo
                if length>0:
                    hit+=length
                    if L>=hi:
                        del z[idx];del self.all[idx]
                    else:z[idx][2]=L
        size=W if retain else hit
        if size:
            self.tick+=1;idx=self.tick
            row=[ident,path,0,size]
            self.all[idx]=row
            if z is None:
                self.by[ident]={idx:row}
            else:z[idx]=row
            self.live+=size-hit
            excess=self.live-self.cap
            if excess>0:
                self.live=self.cap
                while excess>0:
                    first,r=next(iter(self.all.items()))
                    _,p,lo,hi=r
                    if hi-lo<=excess:
                        excess-=hi-lo
                        self.all.popitem(last=False);self.drop(r[0],first)
                    else:r[3]-=excess;excess=0
        assert 0<=hit<=W
        return hit
    def blocks(self):
        for s,a,lo,hi in self.all.values():
            v=[n for i in range(0,len(a),2) for n in range(a[i],a[i]+a[i+1])]
            yield from ((s,i) for i in reversed(v[lo:hi]))

def check():
    """Compare each lookup and the complete live order with a direct per-block implementation."""
    rng=random.Random(631)
    for cap in [1,2,5,18,79,151,441,960]:
        ref=OrderedDict();sys0=PrefixLRU(cap);paths=defaultdict(list);i=0
        for q in range(1150):
            s=rng.randrange(8)
            orig=rng.choice(paths[s]) if paths[s] else []
            m=rng.randrange(len(orig)+1);keep=orig[:m];i+=rng.randrange(3)
            r=keep+list(range(i,i+rng.randrange(1,40)));i=r[-1]+1
            paths[s].append(r)
            if rng.random()<.35:r=rng.choice(paths[s])
            retain=rng.random()<.6
            h=sys0.use(s,encode(r),len(r),retain)
            test=[(s,x) in ref for x in r]
            assert test==sorted(test,reverse=True) and h==sum(test)
            length=len(r) if retain else h
            for x in reversed(r[:length]):
                ref[(s,x)]=None;ref.move_to_end((s,x))
            while len(ref)>cap:ref.popitem(last=False)
            assert list(ref)==list(sys0.blocks())
            assert len(ref)==sys0.live
def weeks(cache,out,limit=None):
    meta=files(out/'free_shards.csv')
    ti=np.load(cache/'start_offsets.npy',allow_pickle=False)
    seg=idx=0;wk0=None;events=[]
    for sid,wk,file,q in read(cache,meta):
        if q['depth']!=0:continue
        if wk!=wk0 and wk0 is not None:
            yield wk0,events
            if limit and wk0>=limit:return
            events=[]
        wk0=wk;anchor=int(ti[idx]);idx+=1
        for g in segments(q['items']):
            seg+=1
            model=g[0]['model'];provider=g[0]['provider'];partition=(model,provider)
            cap=max(sum(u['r'][1::2]) for u in g)<=16384
            human=q['harness']!='eval:swe-bench'
            for j,u in enumerate(g):
                now=anchor+u['start'];end=anchor+u['end']
                path=u['r'];W=sum(path[1::2])
                events.append((now,end,seg,j,partition,path,W,cap and human,len(g)>1))
    if events:yield wk0,events
    assert idx==len(ti)
def summarize(d):
    g=dict(d)
    base=g['work_all']
    g.update(p_relief=(base-g['P'])/base,p_reliefR=(base-g['PR'])/base,
             p_gain=(g['P']-g['PR'])/base,p_fraction=g['D']/base,d_use=g['short']/g['n'],
             p_replay=(g['P']+g['D']-base)/g['D'] if g['D'] else 0,
             p_replayR=(g['PR']+g['D']-base)/g['D'] if g['D'] else 0,
             p_incl_roots=(g['P']-g['PR'])/(base+g['seed']))
    return g
def replay(events,cap,ks,partition=True):
    groups={}
    dim=cap*65536
    raw=defaultdict(Counter)
    for start,end,s,j,part,path,W,typical,chain in events:
        name=part if partition else 0
        if name not in groups:
            groups[name]=(PrefixLRU(dim),[(k,PrefixLRU(dim),PrefixLRU(dim)) for k in ks])
        common,alts=groups[name]
        d=common.use(s,path,W)
        w=(W-d)*16
        # These masks only change reporting; cache pressure always includes the entire pool.
        tags=['all']
        if typical:tags.append('no_eval_cap256')
        if part[0]=='qwen3.6-35b':tags.append('qwen3.6-35b')
        for k,plain,renew in alts:
            if not j:
                assert plain.use(s,path,W)==renew.use(s,path,W)==d==0
                for t in tags:
                    c=raw[k,t];c['seed']+=16*W;c['segments']+=1
                continue
            if w<=k:
                h=renew.use(s,path,W,False)
                for t in tags:
                    c=raw[k,t];c['short']+=1;c['D']+=w;c['refresh']+=int(h>0);c['touched']+=16*h
                    c['work_all']+=w;c['n']+=1;c['positive']+=int(w>0)
                continue
            a=plain.use(s,path,W);b=renew.use(s,path,W)
            # Unlike simple expiry, capacity competition can make a or b larger than d, or a>b.
            for t in tags:
                c=raw[k,t];c['work_all']+=w;c['n']+=1;c['positive']+=int(w>0)
                c['P']+=16*(W-a);c['PR']+=16*(W-b)
                c['p_more_n']+=int(b>a);c['p_less_n']+=int(b<a)
                c['p_more_h']+=16*max(0,b-a);c['p_less_h']+=16*max(0,a-b)
                c['promotion']+=16*max(0,d-a);c['promotionR']+=16*max(0,d-b)
                c['beyond']+=16*max(0,a-d);c['beyondR']+=16*max(0,b-d)
                c['gt8']+=int(d-a>512);c['gt8R']+=int(d-b>512)
                c['read']+=16*a;c['readR']+=16*b
    return raw

def main():
    cache,out=map(Path,sys.argv[1:3])
    check()
    trial='--test' in sys.argv
    total=defaultdict(Counter)
    for wk,e in weeks(cache,out,1 if trial else None):
        if not e:continue
        for order,by,caps in [('start',True,CAPS),('end',True,(4,16)),('start',False,(4,16,64))]:
            e.sort(key=lambda t:(t[0] if order=='start' else t[1],t[2],t[3]))
            for cap in caps:
                raw=replay(e,cap,LIMITS,by)
                for (k,tag),c in raw.items():
                    tail=(order,'model_provider' if by else 'one_pool',cap,k,tag)
                    for group in ['overall','week_'+str(wk),'last4' if wk>12 else 'first12']:
                        total[group,*tail].update(c)
        print(wk,len(e),flush=True)
    rows=[]
    for (sample,order,layout,cap,k,tag),obj in sorted(total.items()):
        if obj['n']==0 or obj['work_all']==0:continue
        for key in ['P','PR','D','promotion','promotionR','beyond','beyondR','short']:obj.setdefault(key,0)
        assert obj['P']+obj['D']-obj['work_all']==obj['promotion']-obj['beyond']
        assert obj['PR']+obj['D']-obj['work_all']==obj['promotionR']-obj['beyondR']
        if not trial and sample=='overall' and tag=='all':assert obj['n']==1160587
        rows.append(dict(sample=sample,clock=order,layout=layout,capacity_Mi=cap,k=k,group=tag,**summarize(obj)))
    z=pd.DataFrame(rows)
    if not trial:write(z.fillna(0),out,'free_lru')
    q=z.query('sample=="overall" and group=="all" and layout=="model_provider" and clock=="start"')
    print(q[['capacity_Mi','k','p_relief','p_reliefR','p_gain','d_use','p_fraction','p_more_n','p_less_n']].round(5).to_string(index=False))
if __name__=='__main__':main()