"""Independent AgentX check. Consecutive, non-overlapping same-model segments.
python -B weka_audit.py SCRATCH OUT [--download]
No raw keys are exported. Ordered strings produce exact closest-prefix lookup
via one predecessor and one successor, without assumptions on block numbers.
"""
import sys,json,bisect,hashlib,itertools,math
from pathlib import Path
from collections import Counter,defaultdict
import numpy as np
import pandas as pd
import weka_fetch
from audit import write

def match(a,b):
    m=min(len(a),len(b))//4
    if not m:return 0
    x=np.frombuffer(a,dtype='<u4',count=m)
    y=np.frombuffer(b,dtype='<u4',count=m)
    w=(x!=y)
    return (int(w.argmax()) if w.any() else m)*64

class Tree:
    def __init__(self):self.q=[]
    def probe(self,b,insert=False):
        j=bisect.bisect_left(self.q,b)
        k=match(self.q[j-1],b) if j else 0
        if j<len(self.q):k=max(k,match(self.q[j],b))
        if insert and (j==len(self.q) or self.q[j]!=b):self.q.insert(j,b)
        return k

def segments(a,style):
    g=[];last=-1e40
    for r in a:
        start=round(r['t']*1000);end=start+round(r['api_time']*1000)
        ok=r['out']>0 and r['in']>0 and start<=end
        if style=='long':ok=ok and r['in']>=8192
        if g and (not ok or g[-1]['model']!=r['model'] or (style!='order' and start<last)):
            yield g;g=[]
        last=max(last,end)
        if ok:g.append(r)
    if g:yield g

def classify(stream,style,who,sid,total,aux):
    for g in segments(stream,style):
        if len(g)<2:continue
        b=[r['b'] for r in g]
        history=Tree();future=Tree();main=Tree()
        future_match=[future.probe(u,True) for u in reversed(b)][::-1]
        streak=0;main_streak=0
        for j,(u,r,late) in enumerate(zip(b,g,future_match)):
            best=history.probe(u,True)
            if not j:main.probe(u,True);continue
            W=r['in'];out=r['out'];cost=out-1
            low=best*2<W
            streak=(streak+1) if low else 0
            mh=main.probe(u)
            assert mh<=best and late<=W
            md_low=mh*2<W
            if not md_low:main.probe(u,True)
            main_streak=main_streak+1 if md_low else 0
            fresh=W-best;never=min(fresh,W-late)
            terminal=j==len(g)-1
            for how,ok in [('all',True),('p',low),('p2',streak>=2),('p3',streak>=3),('md',md_low)]:
                if not ok:continue
                z=total[style,who,how];z['n']+=1;z['output']+=out;z['cost']+=cost
                z['new']+=fresh;z['never']+=never;z['terminal']+=never if terminal else 0
                z['later8']+=never if len(g)-j>=9 else 0
                z['maxrun']=max(z['maxrun'],main_streak if how=='md' else streak)
                z['chains']+=int(j==1) if how=='all' else 0
                z['zero']+=int(best==0)
                z['hit']+=best;z['W']+=W
                aux[style,who,how].add(sid)

def main():
    root,out=map(Path,sys.argv[1:3])
    path=weka_fetch.fetch(root) if '--download' in sys.argv else root/'weka_v7.jsonl'
    assert weka_fetch.verified(path)
    stats=defaultdict(Counter);by=defaultdict(Counter);aux=defaultdict(set)
    tests=Counter()
    with path.open('rb') as f:
        for sid,line in enumerate(f,1):
            item=json.loads(line)
            assert item['block_size']==64 and item['hash_id_scope']=='local'
            groups=[[u for u in item['requests'] if 'hash_ids' in u]]
            groups.extend(u['requests'] for u in item['requests'] if 'requests' in u)
            for ii,g in enumerate(groups):
                who='main' if not ii else 'sub'
                z=stats[who];z['groups']+=1
                m=Tree();last=None;end=-1e40
                for j,r in enumerate(g):
                    ids=r.pop('hash_ids');assert 64*len(ids)==r['in']
                    a=np.array(ids,dtype='<u4')
                    if a.size:assert int(a.max())<2**32
                    b=r['b']=a.tobytes()
                    W=r['in'];h=m.probe(b,True)
                    if sid%31==1 and ii<=3 and 0<j<45:
                        assert h==max(match(o['b'],b) for o in g[:j])
                        tests['pairs']+=j
                    z['n']+=1;z['W']+=W;z['output']+=r['out'];z['any']+=h
                    t=round(r['t']*1000);dur=round(r['api_time']*1000)
                    z['nonpositive']+=int((W<=0) or (r['out']<=0))
                    if last is not None:
                        k=match(last['b'],b);z['adj']+=k
                        z['paired']+=1;z['paired_W']+=W;z['paired_hit']+=h
                        z['overlap']+=int(t<end);z['switch']+=int(r['model']!=last['model'])
                        z['regress']+=int(r['t']<last['t'])
                        z['rewrite']+=int(k<last['in'])
                        z['replace']+=int(k<min(W,last['in']))
                        z['adjusted']+=min(W,last['in'])-k
                        z['lost']+=(W-k) if k<last['in'] else 0
                    last=r;end=max(end,t+dur)
                for style in ['strict','long','order']:
                    classify(g,style,who,sid,by,aux)
            if sid%50==0:print('processed',sid,flush=True)
    assert sid==393
    assert stats['main']['n']==56798 and stats['sub']['n']==42029 and stats['sub']['groups']==1697
    assert sum(z['W'] for z in stats.values())==21635381376 and sum(z['output'] for z in stats.values())==106474498
    records=[]
    for who,z in stats.items():
        records.append(dict(who=who,**z,adj_ratio=z['adj']/z['paired_W'],best_ratio=z['any']/z['W'],
                            best_pairs=z['paired_hit']/z['paired_W'],lost_ratio=z['lost']/z['paired_W']))
    write(records,out,'weka_checks')
    summary=[]
    for style,who,how in itertools.product(['strict','long','order'],['main','sub'],['all','p','p2','p3','md']):
        key=style,who,how
        z=by[key];a=by[style,who,'all']
        summary.append(dict(style=style,who=who,by=how,sessions=len(aux[key]),**z,
            frac_n=z['n']/a['n'],frac_tokens=z['cost']/a['output'],sample_new=z['new']/a['new'],
            lost_share=(z['never']-z['terminal'])/a['new']))
    write(pd.DataFrame(summary).fillna(0),out,'weka_groups')
    print(records,tests)
if __name__=='__main__':main()
