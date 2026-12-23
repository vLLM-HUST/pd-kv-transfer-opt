"""Limits of exchanging recurrent layer inputs versus sending states or moving the whole prefill.
Hypotheses only. No timing data outside observed link pressure. Requires joined, plan, granularity.
Respects the model configuration and measured rank sizes. Does not assume heterogeneous bit fidelity.
"""
import numpy as np
import pandas as pd
from scipy.optimize import linprog
from pathlib import Path
import math,sys,hashlib,json
from audit import STATE,ATT,PAGE,write
from pressure import solve
from placement import BYTE,tri,Conf,load,run_session

# BF16 post-RMSNorm activations. TP ranks may need a second copy, modeled separately.
H,G,N,V,K,DK,DV,QA,KV,HD,M=2048,30,10,32,16,128,128,16,2,256,512
CONV=G*(2*K*DK+V*DV)*3*2
MEMORY=G*V*DK*DV*4
assert STATE==MEMORY+CONV==64389120
assert BYTE==2*2*KV*HD*N==20480
# Three cost proxies. No conversion to device time or equivalence across operators.
# Count multiply/add as 2, omit layer norms, gate nonlinearity, router and convolution.
QKV=2*H*(K*DK*2+V*DV+V*2)
# 7s for scaling, memory read, rank-one update, readout vs 5s excluding readout.
UPDATE=V*DK*DV*5
GFULL=QKV+2*H*(V*DV*2)+7*V*DK*DV
AFULL=2*H*(3*QA*HD+2*KV*HD)
FF=2*H*M*3*(8+1)
LINEAR=(GFULL+FF)*G+(AFULL+FF)*N
ATT_C=4*QA*HD*N
PROJ=G*(QKV+UPDATE)
GROUP=N*(2*(GFULL+FF)+QKV+UPDATE)
# Raw log uses BF16 post-conv K,V, one FP32 decay, and one BF16 beta per value head.
# Transport convolution endpoint as well. Assumes grouped K (not its expanded form).
LOG=G*((K*DK+V*DV)*2+V*(4+2))
WIDTH=2*G*H
GROUP_WIDTH=2*N*H

def verify_config(root):
    raw=(root/'config.json').read_bytes()
    assert hashlib.sha256(raw).hexdigest()=='5e4d7f74fec2f360eb9cfbfcd6ec0c4c76e684d3a11caaed259d9fd9bfbc7944'
    cfg=json.loads(raw)['text_config']
    assert cfg['layer_types']==(['linear_attention']*3+['full_attention'])*10
    assert [cfg[k] for k in ('hidden_size','linear_num_value_heads','linear_num_key_heads','linear_key_head_dim',
            'linear_value_head_dim','num_attention_heads','num_key_value_heads','head_dim','moe_intermediate_size',
            'shared_expert_intermediate_size','num_experts_per_tok','linear_conv_kernel_dim')]==[
            H,V,K,DK,DV,QA,KV,HD,M,M,8,4]
    assert cfg['mamba_ssm_dtype']=='float32'
    return cfg

def opt(x,actions,budget,check=False):
    """Fractional upper envelope per query, then density-sorted fractional knapsack.
    Marginal values are nonincreasing along a query's convex hull, hence the greedy solution respects its order.
    """
    hull=[];L=[];start=0
    for i,(work,base,maybe) in enumerate(zip(x.full_cost,x.wire0,x.ok)):
        if not base:continue
        row=[(0,0,'wire')]
        if maybe:
            for a in actions:
                cost=float(x[a+'_cost'].iloc[i])
                saved=int(base-x[a+'_B'].iloc[i])
                if saved>0:row.append((cost,saved,a))
        row.append((float(work),base,'local'))
        stack=[]
        for c,r,z in sorted(row,key=lambda l:(l[0],-l[1])):
            if stack and stack[-1][1]>=r:continue
            if check and c:L.append((c,r,i))
            if stack and c==stack[-1][0]:
                if r<=stack[-1][1]:continue
                stack.pop()
            while len(stack)>1:
                a,b,_=stack[-2];u,v,_=stack[-1]
                if (r-v)*(u-a)<(v-b)*(c-u):break
                stack.pop()
            stack.append((c,r,z))
        assert stack[-1][2]=='local'
        for (c1,r1,_),(c2,r2,z) in zip(stack,stack[1:]):
            dc=c2-c1;dr=r2-r1
            hull.append((dr/dc,i,z,dc,dr,r2,c2))
    hull.sort(key=lambda t:(-t[0],t[1]))
    use=value=0;last=0;sel={};spent=0
    for den,i,a,c,g,base,t in hull:
        if use>=budget:break
        if use+c>budget:
            last=(budget-use)*den;break
        use+=c;value+=g;sel[i]=(a,base,t)
    if check and budget>0:
        from scipy.sparse import coo_matrix
        mat=coo_matrix(([1.]*len(L)+[t[0]/1e9 for t in L],
                        ([t[2] for t in L]+[len(x)]*len(L),list(range(len(L)))*2)),
                        shape=(len(x)+1,len(L)))
        result=linprog([-t[1]/1e6 for t in L],A_ub=mat,b_ub=[1.]*len(x)+[budget/1e9],bounds=(0,None),method='highs')
        assert result.success and abs(result.fun*1e6+value+last)<200
    assert value==sum(r[1] for r in sel.values())
    pieces={f'n_{z}':sum(a==z for a,r,c in sel.values()) for z in ('local','hidden','groups','log','twice')}
    return dict(used=use,integer_saved=value,relaxed_saved=value+last,split_contribution=last,**pieces)

def config(g,rule='exact',layout='match',factor=1.0,discount=1.,attention=1.):
    # Both sides have identical earlier versions in this screen except in the later "fixed actions" check.
    x=g.copy().reset_index(drop=True)
    w=x[rule]
    anchor=(x.W-w)==x.prev
    assert (x.W-x.best<=w).all()
    x['ok']=anchor & (w>0) if layout=='match' else (w>0)
    x['d']=w
    x['att_label']=BYTE*(x.W-x.best)
    x['wire0']=np.where(w>0,x.att_label+round(STATE*discount),0)
    x['full_cost']=LINEAR*w+attention*ATT_C*tri(x.W,w)
    assert (x.full_cost[w>0]>0).all()
    for name,bwidth,overhead,util in [('hidden',WIDTH,0,PROJ),('twice',2*WIDTH,0,PROJ),
                                    ('groups',GROUP_WIDTH,0,GROUP),('log',LOG,CONV,G*UPDATE)]:
        x[name+'_B']=x.att_label+w*bwidth+overhead
        x[name+'_cost']=factor*util*w
    return x
def critical(u,group):
    x=group.merge(u,on='id',how='left',validate='1:1')
    x['r']=x.start_s+x.p_s+x.d_q_s
    x['e']=x.start_s+x.ttft_s
    rows=[]
    for a in ['wire0','hidden','twice','log','groups']:
        B=x.wire0 if a=='wire0' else x.wire0.where(~x.ok,np.minimum(x.wire0,x[a+'_B']))
        x['b']=B
        report=solve(x,rel='r',due='e',rate=1)
        rows.append(dict(mode=a,n=len(x),volume=int(B.sum()),**report))
    return rows

def analyze_fixed(groups):
    t=[]
    for k in (0,128,256,512,1024,2048):
        c=Conf(limit=k) if k else Conf(route='p')
        for s,g in groups.items():
            run=run_session(g,c)
            for u,turn in zip(run,g):
                row=turn.row
                w=row.exact
                assert w==u['wd']
                if u['fwd'] and u['wp']==w and u['rd']==row.prev:
                    # Same input position, and predecessor available on both sides.
                    # Identical state contents, block shapes and activation visibility must still be verified.
                    aligned=True
                else:aligned=False
                # A causal gap in which the full starting version is not available via the two ledgers
                # is outside this proposed path.
                t.append(dict(k=k,id=row.id,seen=row.seen,end17=row.end17,w=w,aligned=aligned,
                   active=int(u['fwd']>0),fwd=u['fwd'],p=u['p'],d=u['d'],
                   **{a:max(0,STATE-n*w-over) if aligned else 0 for a,n,over in
                   [('hidden',WIDTH,0),('twice',2*WIDTH,0),('groups',GROUP_WIDTH,0),('log',LOG,CONV)]}))
    z=pd.DataFrame(t)
    rows=[]
    for k,q in z.groupby('k'):
        for name,sub in [('plan',q),('seen',q[q.seen]),('no_end17',q[~q.end17])]:
            for a in ['hidden','twice','groups','log']:
                v=sub[a]
                rows.append(dict(group=name,k=k,n=len(sub),mode=a,P=sub.p.sum(),D=sub.d.sum(),via_P=sub.active.sum(),
                     aligned=sub.aligned.sum(),win=(v>0).sum(),before=sub.fwd.sum(),saved=v.sum(),final=sub.fwd.sum()-v.sum(),
                     gain=v.sum()/sub.fwd.sum(),routed_tokens=sub.w[v>0].sum()))
    return rows

def main():
    scratch,out=map(Path,sys.argv[1:3])
    verify_config(scratch)
    x=pd.read_csv(out/'plan.csv')
    d=pd.read_csv(out/'joined.csv')
    g=load(out)
    fixed=analyze_fixed(g)
    write(fixed,out,'act_fixed')
    details=[];curve=[];links=[]
    for name,y in [('plan',x),('seen',x[x.seen]),('no_end17',x[~x.end17])]:
        z=config(y)
        if name=='plan':
            for (series,arm),a in d.groupby(['series','arm']):
                if arm=='A':
                    for r in critical(z,a[['id','start_s','ttft_s','p_s','d_q_s']]):links.append(dict(series=series,**r))
        for rule,layout,factor,discount,attention in [('exact','match',1,1,1),('base','all',1,1,1),
                ('exact','all',1,1,1),('exact','match',2,1,1),('exact','match',4,1,1),
                ('exact','match',1,0.5,1),('exact','match',1,0.25,1),('exact','match',1,1,0)]:
            if name!='plan' and (layout!='match' or factor!=1 or discount!=1 or not attention):continue
            q=config(y,rule,layout,factor,discount,attention)
            total=int(q.wire0.sum())
            proto=dict(group=name,restore=rule,anchor=layout,replay_factor=factor,state_price=discount,
                       attention=attention,n=len(q),total_B=total,base_cost=int(q.full_cost.sum()))
            for action in ('hidden','twice','groups','log'):
                flag=q.ok&(q[action+'_B']<q.wire0)
                relative=q[action+'_cost']/q.full_cost+q[action+'_B']/q.wire0
                details.append(dict(**proto,mode=action,eligible=int(q.ok.sum()),cheaper_B=flag.sum(),
                    below_chord=(flag&(relative<1)).sum(),avoided_B=int((q.wire0-q[action+'_B'])[flag].sum()),
                    flops=q[action+'_cost'][flag].sum(),all_D_for_same=q.full_cost[flag].sum()))
            budgets=[('T'+str(k),float(q.full_cost[q.d<=k].sum())) for k in [128,256,512,1024,2048,4096]]
            for label,budget in budgets:
                k=int(label[1:])
                threshold=q.d<=k
                standard=int(q.wire0[threshold].sum())
                for a in ['local','hidden','twice','groups','log','all']:
                    if a=='local':opts=[]
                    elif a=='all':opts=['hidden','log','groups']
                    else:opts=[a]
                    w=opt(q,opts,budget,check=(name=='plan' and factor==1 and rule=='exact' and layout=='match'
                                        and discount==1 and attention==1 and k in (512,2048)))
                    if a=='local':ref=w
                    assert w['relaxed_saved']+1e-4>=standard and w['relaxed_saved']+1e-4>=ref['relaxed_saved']
                    curve.append(dict(**proto,budget_used=budget,budget=label,mode=a,threshold_saved=standard,
                             left_B=total-w['relaxed_saved'],base_left_B=total-ref['relaxed_saved'],
                             headroom=w['relaxed_saved']-ref['relaxed_saved'],
                             lower=max(0.,w['integer_saved']-ref['relaxed_saved']),
                             upper=w['relaxed_saved']-ref['integer_saved'],**w))
    write(details,out,'act_sizes');write(curve,out,'act_envelope');write(links,out,'act_pressure')
    print('costs',STATE,BYTE,WIDTH,GROUP_WIDTH,LOG,PROJ,GROUP,LINEAR,ATT_C)
    print(pd.DataFrame(fixed).query('group=="plan"')[['k','mode','via_P','aligned','win','before','saved','gain','routed_tokens']].round(5).to_string(index=False),flush=True)
    print(pd.DataFrame(curve).query('group=="plan" and restore=="exact" and anchor=="match" and replay_factor==1 and state_price==1 and attention==1 and mode=="all"')[['budget','base_left_B','left_B','headroom','lower','n_local','n_hidden','n_groups','n_log']].round(1).to_string(index=False))
if __name__=='__main__':main()