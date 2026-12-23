"""Ablations on a chosen offline branch plan, plus latency vs area accounting.
No traffic shaping is run. B-side engine sends no more than previous fully known Attention.
python -B branch_pay.py OUT
"""
from branch_menus import *
def main():
    folder=Path(sys.argv[1]);c=loadchains(folder)
    t=pd.read_csv(folder/'branch_steps.csv')
    x=[];detail=[];counters=[]
    for (tag,method),p in t.groupby(['tag','method']):
        if method not in ('min_count','whole_plus_switch','min_peak','whole','fixed_plus_switch','first'):continue
        for spec in ['as_selected','x_to_a','x_to_b','all_a','all_b','all_x']:
            items=[];zrows=[]
            for ch in c[tag]:
                g=p[p.chain==ch.group].sort_values('i')
                seq=''.join(g.act)
                assert len(seq)==ch.n
                if spec in ('x_to_a','x_to_b'):seq=seq.replace('X',spec[-1].upper())
                if spec.startswith('all_'):seq=spec[-1].upper()*ch.n
                z,r=replay(ch,seq,True)
                if spec=='as_selected':
                    for f in ('near','far','far_out','lane_B','page_B','raw_B'):assert z[f]==g[f].sum()
                zrows.append(z);items+=r
            jobs=pd.DataFrame(items)
            a=pd.DataFrame(zrows)
            f=a.sum().to_dict()
            f['peak_B']=jobs.lane_B.max()
            f.update(method=method,tag=tag,variant=spec,read_B=f['local_read_B']+f['far_read_B'],
                     joint_area=f['near_area']+f['far_area'],all_work=f['near']+f['far'])
            x.append(f)
            if spec=='as_selected':master=jobs
            elif spec in ('x_to_a','x_to_b'):
                assert np.array_equal(master.id,jobs.id)
                z=master[['tag','s','id','act','i','A','B','hit','lane_B']].copy()
                for k in ['near','far','far_out','near','lane_B']:
                    z[k+'_change']=jobs[k]-master[k]
                counters.extend(z.assign(method=method,variant=spec).to_dict('records'))
        for q in master[master.act=='X'].itertuples():
            ch=c[tag][q.chain]
            i=q.i
            b=ch.g.side.iat[i]
            prev=[j for j in range(1,i) if ch.g.side.iat[j]==b]
            if prev:
                assert all(p[(p.chain==q.chain)&(p.i==j)].act.iat[0]=='B' for j in prev)
            # Optimistic advance bytes. A complete lane must match the receiving edition.
            common=max([q.hit]+[int(ch.cut[i,j]) for j in prev])
            prep=128*BYTE*(common//128-q.hit//128)
            rest=q.lane_B-prep
            assert rest>=STATE and rest==ch.bytes(i,common,128)
            detail.append(dict(tag=tag,method=method,id=q.id,W=q.W,out=q.out,prev_B=len(prev),
                near=q.A,far=q.B,start=q.hit,common=common,lane_B=q.lane_B,optimistic_advance_B=prep,
                after_B=rest,link_1s=q.lane_B/125e6,after_1s=rest/125e6))
    write(x,folder,'branch_cost')
    write(detail,folder,'branch_payloads')
    write(counters,folder,'branch_remove')
    print(pd.DataFrame(x).query("tag=='trim' and method=='whole_plus_switch'")[[
        'variant','near','far','far_out','k','lane_B','read_B','near_area','far_area']].to_string(index=False))
if __name__=='__main__':main()