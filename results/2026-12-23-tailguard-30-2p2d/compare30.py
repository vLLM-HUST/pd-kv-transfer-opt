from pathlib import Path
import csv,json,sys,statistics
r=Path('raw')
st=Path('study')
a,b=json.loads((st/'summary.json').read_text())
plans=[list(csv.DictReader((r/(v+'.csv')).open())) for v in 'HB']
assert len(plans[0])==len(plans[1])==230
assert [(v['id'][2:],v['target'],v['original'],v['lane'],v['decode'],v['gap']) for v in plans[0]]==[(v['id'][2:],v['target'],v['original'],v['lane'],v['decode'],v['gap']) for v in plans[1]]
calls=list(csv.DictReader((st/'requests.csv').open()))
def peak(x):
 import itertools
 return max(itertools.accumulate(v for t,v in sorted([(float(e['start']),1) for e in x]+[(float(e['end']),-1) for e in x])))
for row in (a,b):
 rows=[e for e in calls if e['id'].startswith(row['arm']+'-')]
 row['sessions']=len({e['id'].rsplit('-',1)[0] for e in rows})
 row['peak']=peak(rows)
 row['per_D']=[peak([e for e in rows if e['decode']==d]) for d in ['D0','D1']]
 row['local_blocks']=sum(int(e['d_local_blocks']) for e in rows)
 print(row['arm'],row['sessions'],row['peak'],row['per_D'],*(round(row[k],3) for k in ('tokens','seconds','tps','inflight','ttft_ms','bytes','gbps','batch','p_actual','d_hbm','local_blocks')))
print('change',100*(b['tps']/a['tps']-1))
(st/'comparison.json').write_text(json.dumps(dict(run_id=Path.cwd().name,concurrency_per_D=15,clients=30,workload='same 30 SWE sessions in both arms, 1 warm-up per session and 200 measured calls',unlimited=a,capped=b,change=b['tps']/a['tps']-1),indent=2)+'\n')