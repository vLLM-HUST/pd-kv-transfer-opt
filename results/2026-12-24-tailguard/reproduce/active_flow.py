"""An exact accounting of the four observed pilot arms, by decoder.
Always separate whole-run throughput from diagnostic windows. No changes of timing.
The factorization is a symmetric identity; no causal inference or model prediction.
"""
from pathlib import Path
import sys,itertools,math
import numpy as np,pandas as pd
from audit import write
from endpoint_clock import load,K,S

def share(a,b,names):
    out=dict.fromkeys(names,0.)
    for seq in itertools.permutations(names):
        v=dict(a)
        f=lambda:math.prod(v[c] for c in names)
        old=f()
        for k in seq:
            v[k]=b[k];new=f();out[k]+=(new-old)/math.factorial(len(names));old=new
    assert abs(sum(out.values())-math.prod(b[k] for k in names)+math.prod(a[k] for k in names))<1e-7
    return out

def union(u,T,start):
    left=0;h=0
    for a,b in sorted(zip(u[start],u.last_item_ns)):
        assert a<=b
        if a>=T:break
        h+=max(0,min(T,b)-max(a,left))
        left=max(b,left)
    return int(h)

def split_steps(x,y,T):
    # Attribute each segment of [ready, last sample) to the next step. Intervals
    # with the last step after the cutoff are accounted as residue, not as steps.
    m=x.sample_ns.to_numpy()
    assert (np.diff(m)>0).all()
    n=len(m)
    left=np.r_[0,m[:-1]]
    active=np.zeros(n,dtype=np.int64)
    end=0
    for a,b in sorted(zip(y.ready_ns,y.last_item_ns)):
        if a>=T:break
        b=min(b,T)
        a=max(a,end)
        if a>=b:continue
        active+=np.maximum(0,np.minimum(m,b)-np.maximum(left,a));end=b
    assert active.sum()==union(y,T,'ready_ns')
    assert np.all(active<=m-left) and np.all(active>=0)
    # Exposure count at PREVIOUS worker timestamp is used only for continuing batches.
    z=x[['series','arm','decode','step','size','entry','sample_ns']].copy()
    z['ms']=active/1e6
    for c in ['write','read','wire','peer_write','peer_read','size','ends','footprint','qmax','headers']:
        z['was_'+c]=x[c].shift(1,fill_value=0).to_numpy()
    z['regular']=(z.entry==0)&(z.was_ends==0)&(z.was_read==0)
    assert (z.loc[z.regular,'size']==z.loc[z.regular,'was_size']).all()
    check=z.regular&(z.sample_ns<T)
    assert np.allclose(z.loc[check,'ms'],(m-left)[check.to_numpy()]/1e6)
    z['class']=np.select([z.entry==1,z.was_ends>0,z.was_read>0],['entry','departure','read'],default='regular')
    return z[z.sample_ns<T].copy(),active[m>=T].sum()/1e6

def endpoint_metrics(x,y,T):
    z=x[x.sample_ns<T]
    active=union(y,T,'ready_ns')
    first=union(y,T,'first_item_ns')
    n=len(z)
    count=int(z['size'].sum())
    result=dict(span_s=T/1e9,output=count,steps=n,batch=count/n,extra=count-n,tps=count/(T/1e9),
       active_s=active/1e9,net_active_s=first/1e9,usable=active/T,pace=n/(active/1e9),ms=active/n/1e6,
       active_obs=first/T,pace_obs=n/(first/1e9),raw=n/(T/1e9))
    assert abs(result['tps']-result['usable']*result['pace']*result['batch'])<1.e-7
    return result

def summarize_pair(a,b):
    v=share(a,b,['raw','batch'])
    w=share(a,b,['usable','pace','batch'])
    q=share(a,b,['active_obs','pace_obs','batch'])
    return dict(tps_a=a['tps'],tps_b=b['tps'],diff=b['tps']-a['tps'],
          raw2=v['raw'],batch2=v['batch'],usable3=w['usable'],pace3=w['pace'],batch3=w['batch'],
          usable_first3=q['active_obs'],pace_first3=q['pace_obs'],batch_first3=q['batch'],
          a_extra=a['extra'],b_extra=b['extra'],a_active_s=a['active_s'],b_active_s=b['active_s'])

def normal(z,cols):
    vals=z.groupby(cols,observed=True).ms.mean() if len(cols) else None
    if vals is None:return np.full(len(z),z.ms.mean())
    return z.groupby(cols,observed=True).ms.transform('mean').to_numpy()

def mix(tab,ends,dec,run,window):
    # On steady steps use observed pooled stratum means and report order dependence.
    # Separate composition within regular steps from non-regular mass, from the residual
    # of partial intervals at the right edge, and from durations within strata.
    z=pd.concat(tab,ignore_index=True)
    r=z[z.regular].copy()
    base=r.arm=='A'
    def gap(y):return y[~base].mean()-y[base].mean()
    out=[]
    for name,sig in [('local',['was_write']),('peer',['was_peer_write']),('wire',['was_wire']),
                     ('pending_header',['was_headers'])]:
        scale=0
        remainders={}
        a,b=[v[v.regular] for v in tab]
        mass_a=len(a)/len(tab[0])
        mass_b=len(b)/len(tab[1])
        scale=(mass_a+mass_b)/2
        for c in ['entry','departure','read']:
            remainders[c+'_ms']=sum((2*i-1)*m[m['class']==c].ms.sum()/len(m) for i,m in enumerate(tab))
        mass=(mass_b-mass_a)*.5*(b.ms.mean()+a.ms.mean())
        offset=ends[1]/len(tab[1])-ends[0]/len(tab[0])
        S=gap(normal(r,['size']))
        R=gap(normal(r,sig))
        full=gap(normal(r,['size']+sig))
        both=(S+full-R)/2;other=(R+full-S)/2
        inside=gap(r.ms.to_numpy())-full
        diff=((tab[1].ms.sum()+ends[1])/len(tab[1])-(tab[0].ms.sum()+ends[0])/len(tab[0]))
        parts=dict(**remainders,density_ms=mass,batch_ms=scale*both,tag_ms=scale*other,within_ms=scale*inside,
                   edge_ms=offset)
        assert np.isclose(sum(parts.values()),diff,atol=1e-7)
        tt=r.groupby(sig+['size','arm']).size().unstack(fill_value=0)
        single=tt[(tt>0).sum(axis=1)<2].sum().sum()
        row=dict(series=run,window=window,decode=dec,tag=name,n_a=len(tab[0]),n_b=len(tab[1]),stable_a=len(a),stable_b=len(b),
             solo_stratum=single,mean_a=a.ms.mean(),mean_b=b.ms.mean(),share_a=(a[sig[0]]>0).mean(),
             share_b=(b[sig[0]]>0).mean(),diff_ms=diff,raw_batch=S,raw_tag=R,regular_change=gap(r.ms.to_numpy()),
             tag_first=R*scale,tag_last=(full-S)*scale,batch_first=S*scale,batch_last=(full-R)*scale,**parts)
        out.append(row)
    return out

def main(out):
    j,r,k,st=load(out)
    cells=[];defs=[];agg=[];parts=[];r0=[]
    for series in ['pilot','diag']:
        windows={'full':None,'w300':300,'w160':160} if series=='pilot' else {'w300':300}
        for label,h in windows.items():
            tmp=[]
            for decode in ['D0','D1']:
                table=[];end=[];xx=[]
                for arm in ['A','B']:
                    Y=j[(j.series==series)&(j.arm==arm)]
                    y=Y[Y.decode==decode]
                    x=st[(st.series==series)&(st.arm==arm)&(st.decode==decode)]
                    T=int(h*1e9) if h else int(Y.finish_ns.max())
                    metrics=endpoint_metrics(x,y,T)
                    xx.append(metrics)
                    assert metrics['output']==int(x[x.sample_ns<T]['size'].sum())
                    cells.append(dict(series=series,window=label,arm=arm,decode=decode,**metrics))
                    zz,res=split_steps(x,y,T)
                    table.append(zz);end.append(res)
                    for flag,z in zz.groupby('class'):
                        r0.append(dict(series=series,window=label,arm=arm,decode=decode,kind=flag,steps=len(z),
                            sample_sum=z.ms.sum(),mean=z.ms.mean(),write=(z.was_write>0).sum(),batch=z['size'].mean()))
                changes=summarize_pair(*xx)
                row=dict(series=series,window=label,decode=decode,**changes)
                defs.append(row);tmp.append(row)
                q=mix(table,end,decode,series,label)
                for v in q:
                    diff=v['diff_ms']
                    assert np.isclose(diff,xx[1]['ms']-xx[0]['ms'])
                    if abs(diff)>1e-8:
                        for field in ['entry','departure','read','density','batch','tag','within','edge']:
                            v[field+'_credit']=v[field+'_ms']*changes['pace3']/diff
                    parts.append(v)
            g=pd.DataFrame(tmp).sum(numeric_only=True)
            agg.append(dict(series=series,window=label,**g.to_dict()))
    for pre,q in [('metrics',cells),('terms',defs),('aggregate',agg),('mix',parts),('classes',r0)]:
        write(q,out,'active_'+pre)
    s=pd.DataFrame(agg)
    print(s.round(4).to_string(index=False))
    print(pd.DataFrame(parts).query('tag=="local"')[['series','window','decode','mean_a','mean_b','share_a','share_b','solo_stratum','diff_ms','tag_ms','tag_credit','batch_credit','within_credit']].round(3).to_string(index=False))
    af=s.query('window=="full"').iloc[0]
    assert np.allclose([af.tps_a,af.tps_b],[82.261759,71.217672],atol=1e-5)
    win=s.query('window=="w300" and series=="pilot"').iloc[0]
    assert abs(win.raw2+.140)<.001 and abs(win.batch2+9.937)<.001
if __name__=='__main__':main(Path(sys.argv[1]))
