"""Matched fixed-cohort and root-equivalent exposure tests. CLI: four_suite.py <evidence> [phase]."""
from pathlib import Path
from dataclasses import replace
from collections import Counter,defaultdict
from copy import copy
import sys,time,math,random
import pandas as pd,numpy as np
from four_way import Settings,run,requests,output,detail,Replicas

FLAT=Settings(wide=.877)
PACES={'A':1.805,'B':.877}
def cohort(folder,name):
    if name=='short':return requests(folder)
    if name=='slow':return requests(folder,'pilotB','B')
    if name in ['regular','all']:return requests(folder,name)
    if name in ['cleanroots','same216','fastroots','span300','clip300','clip60','clip0','clip60all']:
        g=requests(folder,'all' if name in ['span300','clip60all'] else 'regular' if name.startswith('clip') else 'pilotA')
        if name=='same216':
            ids={x.id for x in requests(folder,'pilotB','B')}
            g=[x for x in g if x.id in ids];k=Counter(x.session for x in g)
            assert len(g)==216
            for x in g:
                x.n_turns=k[x.session]
                assert x.j<x.n_turns
        if name=='cleanroots':
            for x in g:x.root=min(x.root,.5)
        if name=='fastroots':
            v={x.session:x.root for x in requests(folder,'pilotB','B')}
            for x in g:x.root=v[x.session]
        if name.startswith('clip'):
            cap=int(name[4:].replace('all',''))
            for x in g:x.gap=min(x.gap,cap)
        return g
    raise ValueError(name)

def matrix(phase):
    if phase=='primary':
        for name in ['short','slow','regular','all','span300']:
            for place in ['whole','pinned']:
                for tok in [.0175,.0225,.0275]:
                    yield name,'whole',place,replace(FLAT,replica_step=tok)
            for place in ['local','central']+(['one'] if name in ['short','slow'] else []):
                for op,fast in [('serial',False),('serial',True),('tail',False),('tail',True),('all',True)]:
                    for speed in ([.877,1.805] if place!='local' else [.877]):
                        yield name,'standard',place,replace(FLAT,opening=op,early_return=fast,wide=speed)
    elif phase=='timing':
        for name in ['cleanroots','fastroots','same216','clip300','clip60','clip0','clip60all']:
            for place in ['whole','pinned','local','central']:
                modes=['serial','tail'] if place in ['local','central'] else ['serial']
                for op in modes:
                    yield name,'clock',place,replace(FLAT,opening=op,early_return=op=='tail')
    elif phase=='rates':
        for name in ['short','regular','all']:
            for op in ['serial','tail']:
                for speed in [1.,2.,5.,8.]:
                    yield name,'WAN', 'central',replace(FLAT,opening=op,early_return=op=='tail',wide=speed)
                for rate in [.125,.25,.5,2.,8.]:
                    yield name,'local','local',replace(FLAT,opening=op,early_return=op=='tail',local=rate)
    elif phase=='sensitivity':
        for name in ['short','regular','all']:
            # Same grid and same assumptions for both schemes. No new rate fitted to match.
            for label,opts in [
             ('receiver4',dict(staging=.25)),('receiver10',dict(staging=.10)),
             ('write4',dict(write_scale=.25)),('header4',dict(head=.001)),
             ('P_slow',dict(pscale=1.5,pover=.5)),('P_fast',dict(pscale=.75,pover=.1)),
             ('P_0',dict(pover=0.)),('host_slow',dict(shared_local_drag=1.5)),
             ('host_x2',dict(shared_local_drag=2.0)),('ack12',dict(receipt=1.2)),
             ('smallbuf',dict(host_limit=3*1024**3)),('independent',dict(head_skew=.2,head_sigma=.7)),
             ('slow_slot',dict(d_free=.1,d_pad=3)),('diagfit',dict(head=.0045,head_skew=.2,receipt=.15,prefix_read=.0034)),
             ('no_queue',dict(priority=False)),('interfere',dict(write_overlap=1.5)),
             ('nointerfere',dict(write_overlap=0.)),('fast_path',dict(staging=.1,head_sigma=.4,write_overlap=.25,pd_post=.03,receipt=.10,pover=.1)),
             ('tight',dict(staging=.5,shared_local_drag=1.5,write_overlap=.8,p_pad=2,d_pad=3)),
             ('client',dict(rtt=.1))]:
                for place in (['local','central']+(['whole','pinned'] if label in ['client','P_slow','P_fast','P_0','fast_path'] else [])):
                    for op in (['serial'] if place in ['whole','pinned'] else ['serial','tail']):
                        yield name,label,place,replace(FLAT,opening=op,early_return=op=='tail',**opts)
def ratestring(c):
    return c.opening+('_release' if c.early_return else '')
def snapshot(sim):
    z=[]
    for u in sim.un:
        r=u.data
        whole=type(sim)==Replicas
        f=dict(id=u.id,session=r.session,turn=r.turn,position=r.j,output=u.done,root=r.root,gap=r.gap,
            W=r.W,base=r.base,wire=u.wire,request_B=u.wire_request,reply_B=u.wire_reply,
            cross=int(u.cross),hP=(u.site if whole else u.prod.host),hD=(u.site if whole else u.dec.host),
            P=(u.worker if whole else int(u.prod.name[-1])),D=(u.worker if whole else int(u.dec.label[-1])),
            submit=u.submit,p_start=u.start_p,at_first=u.client_first,at_end=u.client_end,first=u.first,last=u.last,
            p_reserve=u.reserve_p,TTFT=u.client_first-u.submit,latency=u.client_end-u.submit,
            TPOT=(u.client_end-u.client_first)/max(1,u.done-1),step_ms=(u.last-u.first)*1000/max(1,u.done-1),
            head_wait=u.start_p-u.submit,stream=u.last-u.first)
        if not whole:
            f.update(p_end=u.placed,p_free=u.release_p,submit_d=u.pre,admitted=u.post,
                    stage_done=u.stage_done,both_ready=u.ready,first_run=u.admit,
                    d_reserve=u.reserve_d,first_batch=u.first_batch,joint=u.joint,d_wait=u.post-u.pre,
                    delivery=u.ready-u.post,producer=u.placed-u.start_p)
        else:f.update(p_end=u.first,p_free=u.freed,producer=u.p_cost)
        z.append(f)
    return pd.DataFrame(z)
def summarize(sim):
    y=output(sim);u=max(sim.un,key=lambda q:q.client_end)
    chain=[x for x in sim.un if x.data.session==u.data.session]
    y.update(last_session=u.data.session,chain_n=len(chain),chain_root=u.data.root,
             chain_tools=sum((x.data.gap+sim.c.fixed_gap) for x in chain[1:]),
             chain_wait=sum(x.start_p-x.submit for x in chain),chain_stream=sum(x.last-x.first for x in chain),
             chain_remaining=sum(x.client_end-x.last+x.first-x.start_p for x in chain))
    assert abs(sum(y['chain_'+k] for k in ['root','tools','wait','stream','remaining'])-u.client_end)<1e-6
    return y

def suite(folder,phase='primary'):
    rows=[];detail=[];sets={};beg=time.monotonic()
    for idx,(name,tag,place,c) in enumerate(matrix(phase)):
        if name not in sets:sets[name]=cohort(folder,name)
        g=sets[name]
        if name=='span300':c=replace(c,cutoff=300.)
        sim=run(g,place,c)
        y=summarize(sim)
        row=dict(idx=idx,phase=phase,cohort=name,tag=tag,variant=ratestring(c),**vars(c),**y)
        rows.append(row)
        if phase=='primary' and ((c.wide==.877 and ((place in ['whole','pinned'] and c.replica_step==.0225) or
                   (place not in ['whole','pinned'] and ratestring(c) in ('serial','tail_release','all_release')))) or
                   (c.wide==1.805 and place=='one' and ratestring(c)=='serial')):
            detail.append(snapshot(sim).assign(idx=idx,cohort=name,variant=ratestring(c),placement=place))
        if idx%10==0:print(phase,idx,name,tag,place,round(time.monotonic()-beg,2),flush=True)
    for n,d in [(phase,pd.DataFrame(rows))]+([('jobs',pd.concat(detail))] if detail else []):
        d.to_csv(folder/f'four_{n}.csv',index=False,float_format='%.10f')
    print('done',phase,len(rows),round(time.monotonic()-beg,2))
if __name__=='__main__':
    for p in sys.argv[2:] or ['primary']:suite(Path(sys.argv[1]),p)
