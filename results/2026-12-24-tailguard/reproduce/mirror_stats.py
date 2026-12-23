"""Convert the mirror raw totals into tables, with threshold and zero-denominator guardrails.
Time is an isolated service cost evaluated at the recorded return epoch, not TTFT.
"""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from audit import write
def summarize(frame):
    z=frame.drop(columns='week').groupby('case k policy t view p_rate'.split(),sort=True).sum().reset_index()
    z['R_TB']=(z.bytes+z.pull_B)/1e12
    z['B_TB']=z.bytes/1e12
    z['P_TB']=z.pull_B/1e12
    z['F_TB']=z.forward/1e12
    z['sends']=z.starts+z['take']
    z['avg_ms']=z.pay_ms/z.n
    z['cond_ms']=z.pay_ms/z.positive.replace(0,np.nan)
    z['race_avg_ms']=z.race_ms/z.n
    z['restore_gain']=1-z.pay_ms/z.base_ms.replace(0,np.nan)
    z['tail1_share']=z.gt1/z.n
    z['tail1_P']=z.gt1/z.cross.replace(0,np.nan)
    z['tail500_share']=z.gt500/z.n
    z['repeat_share']=z['repeat']/z.base.replace(0,np.nan)
    return z
def menu(z):
    return z.loc[((z.policy=='lag')&z.t.isin([0,1024,2048,3072,4096,8192,16384]))|
                    ((z.t==0)&z.policy.isin(['demand','att','att512','att1024','att2048','att4096']))|
                    ((z.policy=='att1024')&z.t.isin([4096,8192]))]
def best(df,eps=1e-8):
    # Compare on identical inputs. Budgets are per input turn, not per wall-clock second.
    A=df.query('view==0 & p_rate==4000 & case=="end"')
    lines=[]
    for k,arm in A.groupby('k'):
        for MB in [1,2,4,8,10,12,14,16,20,30,70]:
            for calls in [.08,.2,.4,1]:
                for m in ['lag','all']:
                    pool=arm.loc[(arm.policy.isin(['lag','demand']) if m=='lag' else arm.k>0)&
                            (arm.R_TB*1e6<=MB*arm.n+eps)&(arm.sends<=calls*arm.n+eps)]
                    if pool.empty:continue
                    for col in ['avg_ms','gt1','gt500']:
                        r=pool.sort_values([col,'avg_ms','sends','R_TB']).iloc[0]
                        lines.append(dict(k=k,MB=MB,calls=calls,menu=m,loss=col,policy=r.policy,t=r.t,
                            mb_used=r.R_TB*1e6/r.n,starts_used=r.sends/r.n,avg_ms=r.avg_ms,gt1=r.gt1,
                            gt500=r.gt500,R_TB=r.R_TB,sends=r.sends))
    return lines
def swe(out):
    x=pd.read_csv(out/'paths.csv').query('finish=="off"')
    actual=pd.read_csv(out/'joined.csv')
    result=[]
    for k in [512,2048]:
        f=x[x.name=='Short'+str(k)]
        for sample,ids in [('plan',f.id),('ex17',f[~f.end17].id)]+[('-'.join(n),a.id) for n,a in actual.groupby(['series','arm'])]:
            q=f[f.id.isin(ids)]
            assert len(q)==len(ids)
            p=q.query('p_lag>0')
            assert (p.p_lag==p.rd-p.rp).all() and (p.ap<=p.rd).all()
            d=p.p_lag.to_numpy(dtype=np.int64)
            wire=((p.rd-p.ap).to_numpy(dtype=np.int64)*20480+64389120)
            for speed in [1000,4000,8000]:
                for link in [.25,1,5]:
                    take=wire/(link*125000000)
                    cost=np.minimum(take,d/speed)
                    per=p.assign(cost=cost).groupby('session').cost.sum()
                    result.append(dict(sample=sample,k=k,n=len(q),output=q.output.sum(),cross=(q.route=='PD').sum(),speed=speed,link=link,
                        positive=len(p),backfill=d.sum(),pulls=(take<d/speed).sum(),wireGB=wire[take<d/speed].sum()/1e9,
                        total_s=cost.sum(),average_ms=1000*cost.sum()/len(q),positive_ms=1000*cost.mean(),
                        worst_s=cost.max(),max_chain_s=per.max(),over_500=(cost>.5).sum(),over_1000=(cost>1).sum()))
    write(result,out,'mirror_swe')
def main():
    out=Path(sys.argv[1])
    either=[];eff=[]
    orig=pd.read_csv(out/'mirror_weeks.csv')
    for name in ['grid','endpoints']:
        df=pd.read_csv(out/f'mirror_{name}.csv')
        if name=='grid':
            keys='week case k policy t view p_rate'.split()
            a=orig.set_index(keys);b=df.set_index(keys);inter=a.index.intersection(b.index)
            assert len(inter)>1000 and np.allclose(a.loc[inter].values,b.loc[inter].values,rtol=1e-11,atol=1e-10)
            print('common parameter records',len(inter))
        for split,sub in [('full',df),('first12',df[df.week<=12]),('last4',df[df.week>12])]:
            t=summarize(sub)
            counts=dict(full=1160587,first12=530798,last4=629789)
            assert t[t.view==0].n.eq(counts[split]).all()
            assert t.groupby(['view','k']).base.nunique().max()==1
            assert np.all(t.pay_ms<=t.base_ms+.00001)
            assert t.query("policy=='demand'").restore_gain.abs().max()<1e-10
            sel=menu(t)
            either.append(sel.assign(sample=split,boundary=name))
            eff.extend(dict(sample=split,boundary=name,**r) for r in best(t))
    t=pd.concat(either,ignore_index=True)
    z=t.query("sample=='full' & view==0 & k==2048 & p_rate==4000 & case=='end' & boundary=='grid'")
    print(z[['policy','t','R_TB','sends','avg_ms','cond_ms','gt500','gt1','restore_gain']].round(4).to_string(index=False))
    write(t,out,'mirror_summary')
    write(eff,out,'mirror_budget')
    swe(out)
if __name__=='__main__':main()