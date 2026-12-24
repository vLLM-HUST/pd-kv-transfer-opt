"""Conservation checks. Upper bound on how much nominal serialized service could fit inside
selected portions of real send-call windows. Min cuts certify the upper bounds with integer times.
Assumes P-host wall deltas agree with the pacing clock over these intervals; no one-way delay calculation.
"""
import sys,collections
from pathlib import Path
import networkx as nx
import pandas as pd

def cells(g):
    left=collections.defaultdict(set);right=collections.defaultdict(set)
    for x in g.itertuples():
        left[x.begin_ns].add(x.seq);right[x.end_ns].add(x.seq)
    running=set();t=0;intervals=[];sumw=collections.Counter()
    for a in sorted(set(left)|set(right)):
        if running:
            intervals.append((t,a,tuple(sorted(running))))
            for k in running:sumw[k]+=a-t
        running.difference_update(right[a]);running.update(left[a]);t=a
    assert not running and sumw==dict(zip(g.seq,g.elapsed_ns))
    return intervals
def bound(g,ivs,lo):
    graph=nx.DiGraph()
    graph.add_node('root');graph.add_node('sink')
    for x in g.itertuples():graph.add_edge('root',x.seq,capacity=x.ideal_ns)
    dur=0
    for n,(t,a,keys) in enumerate(ivs,1):
        if len(keys)<lo:continue
        graph.add_edge(-n,'sink',capacity=a-t);dur+=a-t
        for k in keys:graph.add_edge(k,-n,capacity=a-t)
    value,(inside,outside)=nx.minimum_cut(graph,'root','sink')
    # Cut verification independent of the optimizer. Requests on the source side
    # can use only cells intersecting one of their own send windows.
    ids={x for x in g.seq if x in inside}
    cover=sum(a-t for t,a,keys in ivs if len(keys)>=lo and ids.intersection(keys))
    others=sum(x.ideal_ns for x in g.itertuples() if x.seq not in ids)
    assert cover+others==value and 0<=value<=dur
    if lo==1:assert value==g.ideal_ns.sum()
    return dict(min_active=lo,wall_s=dur/1e9,cover_s=cover/1e9,others_s=others/1e9,
                unpriced_min_s=(dur-value)/1e9,inside=' '.join(map(str,sorted(ids))))
def main(folder):
    d=pd.read_csv(folder/'pace_flows.csv');out=[]
    for (s,a,p),g in d.groupby(['series','arm','phase']):
        ivs=cells(g)
        for lo in range(1,5):out.append(dict(series=s,arm=a,phase=p,**bound(g,ivs,lo)))
    table=pd.DataFrame(out)
    table.to_csv(folder/'pace_overlap.csv',index=False)
    print(table[table.phase=='test'].drop(columns='inside').round(4).to_string(index=False))
if __name__=='__main__':main(Path(sys.argv[1]))
