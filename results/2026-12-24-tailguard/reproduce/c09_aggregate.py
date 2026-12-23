"""Aggregate the exact makespan identity. Fixed 96-chain closed clients. No counterfactual scheduler."""
import sys
import pandas as pd
import numpy as np
from pathlib import Path
from audit import write
def main():
    out=Path(sys.argv[1])
    r=pd.read_csv(out/'c09_rates.csv').set_index('arm')
    p=pd.read_csv(out/'c09_pairs.csv')
    c=pd.read_csv(out/'c09_clients.csv')
    results=[]
    for label,grp in p.groupby('test'):
        baselines=grp.base.unique()
        assert len(baselines)==2
        avg=r.loc[baselines].select_dtypes(include='number').mean()
        new=r.loc[label]
        v=grp[grp.group=='local'];w=grp[grp.group=='remote']
        cost=v.sum_per_chain.mean()
        saving=w.sum_per_chain.mean()
        slack=new.drain-avg.drain
        residual=new.elapsed_s-avg.elapsed_s-cost-saving-slack
        assert abs(residual)<1e-5
        arm=c[c.test==label]
        matrix=arm.groupby('session').agg(old=('old','mean'),new=('new','mean'),paid=('paid','mean'),rest=('rest','mean'))
        assert matrix.shape==(96,4)
        results.append(dict(test=label,bases='|'.join(baselines),base_total_t=2*avg.elapsed_s,base_total_output=int(2*avg.out),base_elapsed=avg.elapsed_s,
             base_tps=avg.out/avg.elapsed_s,new_elapsed=new.elapsed_s,new_output=new.out,new_tps=new.tps,rel=avg.elapsed_s/new.elapsed_s-1,
             n_local=v.n.iloc[0],n_remote=w.n.iloc[0],wire_delta=new.wire_GB/avg.wire_GB-1,
             local_ttft=v.ttft_new.mean(),local_base=v.ttft_base.mean(),remote_ttft=w.ttft_new.mean(),remote_base=w.ttft_base.mean(),
             local_chain_s=cost,remote_chain_s=saving,mean_chain_s=cost+saving,drain_delta=slack,elapsed_delta=new.elapsed_s-avg.elapsed_s,
             added_drain_share=-slack/(cost+saving),remote_kv=w.kv_diff.mean(),remote_dispatch=w.dispatch_diff.mean(),
             remote_p=w.forward_diff.mean(),remote_other=w.residual_diff.mean(),remote_queue=w.in_queue_diff.mean(),
             remote_transfer=w.transfer_diff.mean(),n_chain_faster=(matrix.new<matrix.old).sum(),
             n_chain_faster_both=arm.assign(yes=arm.new<arm.old).groupby('session').yes.all().sum(),
             n_local_slower=(matrix.paid>0).sum(),n_remote_faster=(matrix.rest<0).sum(),
             win_min=(matrix.old-matrix.new).min(),win_median=(matrix.old-matrix.new).median(),win_max=(matrix.old-matrix.new).max()))
    y=pd.DataFrame(results)
    print(y.T.to_string(index=True))
    write(y,out,'c09_aggregate')
if __name__=='__main__':main()