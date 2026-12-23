"""How much of one node at ONE site can remove the apparent integer capacity jump?
Extends the four recipes; no service-rate or queuing claims about a multiplexed node.
"""
from pathlib import Path
from paper_capacity import Rates,pr_A
from audit import write
from scipy.optimize import linprog
import numpy as np,itertools,sys

def minimum(a,speed,target,cap,site):
    A=pr_A(a,a.near_decode*speed)
    # x,y,z,c = recipe rates. e=extra node demand for the secondary role.
    best=None
    for i,j in itertools.product(range(9),range(5)):
        for k in ([0,1] if site=='near' else [2,3]):
            b=[i,8-i,j,4-j]
            if b[k^1]<1:continue
            u=np.zeros((5,5));u[:,:4]=A
            # One dedicated role gives its time to the other. The flexing node may leave
            # unused time, so e lower bounds time lent at unit efficiency.
            u[k,4]=-1;u[k^1,4]=1
            r=linprog([0.,0.,0.,0.,1.],A_ub=u,b_ub=b+[cap],A_eq=[[1.,1.,1.,1.,0.]],
                    b_eq=[target],bounds=[(0.,None)]*4+[(0.,1.)],method='highs')
            if r.success and (best is None or r.fun<best['lend']-1e-8):
                W=A@r.x[:4]
                assert W[-1]<=cap+1e-6 and sum(W[:2])<=8+1e-7 and sum(W[2:4])<=4+1e-7
                best=dict(near_P=i,far_P=j,added=['nearP','nearD','farP','farD'][k],lend=r.fun,
                       near_p_w=W[0],near_d_w=W[1],far_p_w=W[2],far_d_w=W[3],egress=W[4],
                       near_mix=r.x[0],far_mix=r.x[1],whole=r.x[2],cross=r.x[3])
    return best

def main():
    out=Path(sys.argv[1]);a=Rates()
    records=[]
    for s,t,cap,loc in itertools.product([1.,1.5,2.],[3.08,3.081,3.24],[0.,.30,4.,8.],['near','far']):
        z=minimum(a,s,t,cap,loc)
        records.append(dict(factor=s,rate=t,cap=cap,site=loc,feasible=z is not None,**(z or {})))
    write(records,out,'prfaas_flex')
if __name__=='__main__':main()