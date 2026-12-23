"""Independent week-1 verification of the background/return sensitivity.
Use expanded block IDs, lexicographic sorting and range minima to recover
pairwise prefix lengths. Use an event heap and an ordered dictionary per link,
independent of the packing program and the C++ index and queue.
"""
from pathlib import Path
import sys,heapq,math
from collections import Counter,defaultdict,OrderedDict
from itertools import groupby
import numpy as np
import pandas as pd
from free_lru import weeks
from audit import write

B,F=20480,64389120

def bases(events):
    data=[];pairs={}
    for seg,rows in groupby(events,key=lambda e:e[2]):
        rows=list(rows)
        if len(rows)==1:continue
        order=[]
        for st,en,s,j,part,r,W,typical,_ in rows:
            # Big-endian unsigned IDs make bytewise sort lexicographic on IDs.
            line=np.concatenate([np.arange(a,a+b,dtype='>i4') for a,b in zip(r[::2],r[1::2])]).astype('>i8')
            assert len(line)==W
            order.append((line.tobytes(),j))
            data.append((st,en,s,j,part,W*16))
        order.sort()
        mat=np.zeros([len(rows)]*2,np.int32)
        ix=[v[1] for v in order]
        for i,(key,j) in enumerate(order):
            mat[j,j]=2*len(key)
            if not i:continue
            a,b=order[i-1][0],key
            x=min(len(a),len(b))
            bad=np.frombuffer(a[:x],dtype='>i8')!=np.frombuffer(b[:x],dtype='>i8')
            common=int(bad.argmax())*16 if bad.any() else 2*x
            h=ix[i-1];other=ix[:i]
            mat[j,other]=mat[other,j]=np.minimum(common,mat[h,other])
        pairs[seg]=mat
    return data,pairs

def reference(data,pairs,k,ends,policy,t,rate,case='end'):
    fast=5 if case=='fast' else .25 if case=='slow' else 1
    bg=.25 if case=='quarter' else fast
    startup={'start100':100,'start500':500}.get(case,0)
    D=defaultdict(list);P=defaultdict(list);A=defaultdict(list);H=defaultdict(list)
    pending=defaultdict(OrderedDict);board={};events=[];meter=Counter()
    def best(i,idx,exact):
        if not idx:return 0
        s,j=data[i][2:4]
        matrix=pairs[s];v=matrix[j,idx]
        if exact:v=np.where(v==matrix[idx,idx],v,0)
        return int(max(v))
    def known(i):
        s=data[i][2]
        return max(best(i,P[s],ends),best(i,H[s],True)),best(i,A[s],False)
    def schedule(part,now):
        while pending[part] and part not in board:
            s,i=pending[part].popitem(last=False)
            _,_,_,j,_,w=data[i];h,a=known(i)
            if h==w:continue
            end=True
            if policy=='lag' and w-h<t:continue
            if policy=='att':end=False
            if policy.startswith('att') and policy!='att':
                end=t>0 and w-h>=t
                if not end and w-a<int(policy[3:]):continue
            size=(w-a)*B+F*end
            if not size:continue
            dur=size/(125000*bg)+startup
            meter.update(dict(starts=1,bytes=size,states=int(end),busy=dur))
            board[part]=(i,end)
            heapq.heappush(events,(now+dur,0,i))
    conn={}
    for i,(st,en,s,j,part,w) in enumerate(data):
        M=best(i,D[s],ends);D[s].append(j);d=w-M
        local=(d<=k and j>0)
        conn[i]=(M,d,local)
        heapq.heappush(events,(en if local else st,1,i))
    while events:
        now,incoming,i=heapq.heappop(events)
        st,en,s,j,part,w=data[i]
        if not incoming:
            u,end=board.pop(part)
            assert u==i
            A[s].append(j)
            if end:H[s].append(j)
            schedule(part,now)
            continue
        M,d,local=conn[i]
        if j==0:
            A[s].append(j);P[s].append(j);continue
        meter.update(dict(n=1,local=int(local)))
        if s in pending[part]:
            del pending[part][s];meter['overwritten']+=1
        if local:
            meter['d']+=d
            if policy!='demand':
                pending[part][s]=i
                schedule(part,now)
        else:
            h,a=known(i);gap=M-h;att=max(0,M-a)
            wait=gap*1000/rate;transfer=(F+B*att)/(125000*fast)+startup
            use=wait>transfer+1e-9
            pay=min(wait,transfer)
            meter.update(dict(p=d,cross=1,forward=d*B+F,gap=gap,remain=int(gap>0),
                need_att=att,gt250=int(pay>250),gt500=int(pay>500),gt1=int(pay>1000),gt2=int(pay>2000),
                take=int(use),pull_B=(F+B*att)*use,repeat=gap*(not use),pay_ms=pay))
            A[s].append(j);P[s].append(j)
    assert not board and not any(pending.values())
    return meter

def main():
    tmp,out=map(Path,sys.argv[1:3])
    wk,e=next(weeks(tmp,out,1))
    data,pairs=bases(e)
    assert wk==1 and len(data)==10091
    print('Expanded first week',len(data),len(pairs),flush=True)
    result=[]
    for file in ['grid','endpoints']:
        c=pd.read_csv(out/('mirror_'+file+'.csv')).query('week==1 and view==0')
        c=c.set_index(['k','policy','t','p_rate','case'])
        for k in [512,2048]:
            for policy,t,r,case in [('demand',0,4000,'end'),('lag',0,4000,'end'),
                ('att',0,1000,'quarter'),('lag',4096,4000,'fast'),('att1024',4096,8000,'start500'),
                ('att2048',0,4000,'end'),('att',0,4000,'end'),('lag',2048,8000,'slow')]:
                ref=reference(data,pairs,k,file=='endpoints',policy,t,r,case)
                rec=c.loc[(k,policy,t,r,case)]
                keys='n local p d cross gap remain need_att starts states bytes overwritten forward busy gt250 gt500 gt1 gt2 take pull_B repeat pay_ms'.split()
                for col in keys:
                    assert math.isclose(ref[col],rec[col],rel_tol=1e-10,abs_tol=1e-6),(file,k,case,policy,t,r,col,ref[col],rec[col])
                result.append(dict(file=file,k=k,case=case,policy=policy,t=t,r=r,rows=ref['n'],
                    metrics=len(keys),max_diff=max(abs(ref[col]-rec[col]) for col in keys)))
    write(pd.DataFrame(result),out,'mirror_checks')
    print(len(result),'matched',sum(i['metrics'] for i in result))

if __name__=='__main__':main()