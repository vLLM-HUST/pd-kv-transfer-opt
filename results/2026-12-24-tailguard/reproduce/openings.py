"""Fixed-trace D idle time and memory intersections, not a simulation of a new policy.
For discrete slots a max bipartite matching solves the no-carry case. In carry mode a
local history must fit until original D admission, even after its local work slot.
No output execution or bandwidth is charged, the observed schedule never changes.
"""
from audit import *
from scipy.sparse import csr_matrix, vstack
from scipy.sparse.csgraph import maximum_bipartite_matching
from scipy.optimize import milp, Bounds, LinearConstraint

LIMIT=172
def union(intervals,lo,hi):
    z=[]
    for a,b in sorted(intervals):
        a,b=max(lo,a),min(hi,b)
        if a>=b:continue
        if z and z[-1][1]>=a-1e-10:z[-1]=(z[-1][0],max(z[-1][1],b))
        else:z.append((a,b))
    return z

def make(v,end):
    t=np.unique(np.clip(np.r_[0,end,v.enqueue,v.ready,v.end],0,end))
    a,b=t[:-1],t[1:]
    def covers(left,right):
        return (left.values[None,:]<=a[:,None])&(right.values[None,:]>a[:,None])
    waiting=covers(v.enqueue,v.ready)
    live=covers(v.ready,v.end)
    slots=(live|waiting)
    w=waiting.sum(axis=1);running=live.sum(axis=1)
    # Nominal request block slots, no device free counters on D. Excludes output growth.
    blocks=slots@v.blocks.values
    assert max(blocks)<=LIMIT and slots.sum(axis=1).max()<=16
    gap=running==0
    no_output=union(zip(a[gap],b[gap]),0,end)
    idle_kv=gap&(w>0)
    info=dict(n=len(v),no_output_s=(b-a)[gap].sum(),idle_kv_s=(b-a)[idle_kv].sum(),
              no_pending_s=(b-a)[gap&(w==0)].sum(),n_idle=len(no_output),longest=max(y-x for x,y in no_output),
              max_blocks=max(blocks),max_reqs=slots.sum(axis=1).max(),
              mean_when_pending=np.average(blocks[idle_kv],weights=(b-a)[idle_kv]))
    for mark in [.1,.2,.5,1.,2.,5.]:
        info['usable_'+str(mark)]=sum(y-x for x,y in no_output if y-x>=mark)
    for cap in [8,16,32,48,64]:
        info['pending_lt'+str(cap)]=(b-a)[idle_kv&(LIMIT-blocks<cap)].sum()
    return dict(t=t,block=blocks,count=slots.sum(axis=1),w=w,run=running,
                idle=no_output,info=info,deadline=end)

def immediate(v,w,sec,reserve,offset=0):
    # If an arrival can use a contiguous gap immediately. Collisions between arrivals unchecked.
    t=w['t'];when=v.start.values+offset
    finish=when+sec
    over=(t[None,:-1]<finish[:,None])&(t[None,1:]>when[:,None])
    ok=(finish<=w['deadline'])&(finish<=v.p_first.values)&(when>=0)
    quiet=ok & ~(over&(w['run'][None,:]>0)).any(axis=1)
    extra=(w['block'][None,:]+v.blocks.values[:,None]+reserve>LIMIT)
    space=quiet & ~(over&extra).any(axis=1)
    return quiet,space

def matrix(v,w,sec,reserve,chop=0,shift=0):
    t=w['t']
    starts=np.concatenate([np.arange(a+shift,b-sec+1e-9,sec) for a,b in w['idle']])
    finish=starts+sec
    assert all(starts[1:]>=finish[:-1]-1e-8)
    on=(t[:-1][None,:]<finish[:,None]-1e-8)&(t[1:][None,:]>starts[:,None]+1e-8)
    nm=(on*w['block']).max(axis=1)
    assert not (on&(w['run']>0)).any()
    e=(v.start.values[:,None]+chop<=starts[None,:])&(finish[None,:]<=v.p_first.values[:,None]-chop)
    f=(nm[None,:]+reserve+v.blocks.values[:,None]<=LIMIT)&e
    return starts,finish,e,f

def maxmatch(g):
    if not g.any():return 0
    return int((maximum_bipartite_matching(csr_matrix(g),perm_type='column')>=0).sum())

def parking(v,w,reserve,starts,f):
    # Latest available slots are sufficient for many instances. Use exact binary programming.
    idx,col=np.where(f)
    if not len(idx):return 0
    # Discretise only resource increases. A local copy starts consuming nominal blocks
    # at the beginning of its slot and returns to the original accounting at D enqueue.
    # Some capacity is freed when old jobs finish. Including each resource change is exact.
    ts=np.unique(np.r_[w['t'][:-1],starts[col]])
    pos=np.searchsorted(w['t'],ts,side='right')-1
    end=v.enqueue.values[idx];begin=starts[col]
    assert (end>=begin).all()
    caps=LIMIT-reserve-w['block'][pos]
    nslots=16-w['count'][pos]
    rows=ts[:,None]
    active=(rows>=begin[None,:])&(rows<end[None,:])
    n=len(idx);u=np.arange(n)
    head=csr_matrix((np.ones(n),(idx,u)),shape=(len(v),n))
    per=csr_matrix((np.ones(n),(col,u)),shape=(len(starts),n))
    # Reserve is only required for new residents and is never imposed on the frozen baseline alone.
    lim=np.r_[np.ones(len(v)+len(starts)),caps.clip(min=0),nslots]
    mat=vstack((head,per,csr_matrix(active*v.blocks.values[idx]),csr_matrix(active)),format='csr')
    fit=milp(-np.ones(n),integrality=np.ones(n),bounds=Bounds(0,1),
         constraints=LinearConstraint(mat,-np.inf,lim),options={'mip_rel_gap':0,'time_limit':45})
    assert fit.success,fit.message
    x=np.round(fit.x).astype(int)
    assert (mat@x<=lim+1e-6).all() and abs(-fit.fun-x.sum())<1e-6
    return int(x.sum())

def check(w,root,home):
    q=pd.read_csv(root/'queues.csv')
    for key,infile in [('no_output_s','_no_runnable_s'),('idle_kv_s','_idle_with_kv_s')]:
        value=q[home+infile].sum()
        assert abs(w['info'][key]-value)<1e-5,(key,value,w['info'][key])


def main():
    base,out=map(Path,sys.argv[1:3])
    jobs=pd.read_csv(out/'job_events.csv')
    R=pd.read_csv(out/'rank_events.csv')
    # The time before either rank begins restore is a possible (much later) cancellation point,
    # but even here both sides have already spent capacity and P has already computed.
    first=R.groupby(['series','arm','home','id'])['get'].min().reset_index()
    jobs=jobs.merge(first,on=['series','arm','home','id'],validate='1:1').rename(columns={'get':'lookup_at'})
    facts=[];fit=[];rescues=[];loops=[]
    for (s,k,h),v in jobs.groupby(['series','arm','home']):
        group=dict(series=s,arm=k,home=h)
        arm=(base if s=='pilot' else base/'diagnosis')/k
        for span in ([300,35,200] if s=='diag' else [300,160]):
            w=make(v,span)
            if span==300:check(w,arm,h)
            tag=dict(**group,horizon=span)
            z=v[v.start<span].copy()
            facts.append(dict(**tag,submissions=len(z),**w['info']))
            for mark in ('planned','exact'):
                for cutoff in ([512,2048] if span==300 else [512]):
                    y=z[z[mark]<=cutoff].reset_index(drop=True)
                    for sec in ([.1,.2,.5,1.,2.] if span==300 else [.2,.5]):
                        for reserve in ([0,16,32] if span==300 and mark=='exact' and cutoff==512 and sec in [.2,.5] else [0]):
                            sens=[0,.02] if span==300 and sec==.5 and reserve==0 and mark=='exact' and cutoff==512 else [0]
                            for chop in sens:
                                for shift in ([0,.5*sec] if chop else [0]):
                                    quiet,space=immediate(y,w,sec,reserve)
                                    starts,ends,e,f=matrix(y,w,sec,reserve,chop,shift)
                                    mt,mf=maxmatch(e),maxmatch(f)
                                    hold=None
                                    if sec in (.2,.5,1.) and mark=='exact' and cutoff==512 and span==300 and chop==0:
                                        hold=parking(y,w,reserve,starts,f)
                                        assert hold<=mf
                                    fit.append(dict(**tag,restore=mark,cut=cutoff,seconds=sec,reserve=reserve,
                                               margin=chop,slot_offset=shift,n=len(y),instant=quiet.sum(),
                                               instant_space=space.sum(),eligible=e.any(axis=1).sum(),feasible=f.any(axis=1).sum(),
                                               assigned=mt,assigned_space=mf,held=hold,slots=len(starts)))
                        if span==300 and mark=='exact' and cutoff==512:
                            begin=end=None
                            ss,ee,_,_=matrix(y,w,sec,0)
                            for field in ['lookup_at','ready']:
                                ok=(y.enqueue.values[:,None]<=ss[None,:])&(ee[None,:]<=y[field].values[:,None])
                                rescues.append(dict(**tag,until=field,seconds=sec,n=len(y),eligible=ok.any(axis=1).sum(),assigned=maxmatch(ok)))
            if span==300:
                for a,b in w['idle']:
                    ii=(w['t'][:-1]>=a)&(w['t'][1:]<=b)
                    loops.append(dict(**group,begin=a,end=b,duration=b-a,max_blocks=max(w['block'][ii]),
                             min_blocks=min(w['block'][ii]),pending_s=np.diff(w['t'])[ii&(w['w']>0)].sum()))
        print(s,k,h,'done',flush=True)
    for records,file in [(facts,'vacancy'),(fit,'opportunity'),(rescues,'rescue'),(loops,'free_intervals')]:
        write(records,out,file)

if __name__=='__main__':main()