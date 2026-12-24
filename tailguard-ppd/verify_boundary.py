"""Verify exposed choices, recurrent groups and complete attention history in split handoffs."""
from evidence import ROOT,load,read,write,records,batches


def verify(d,a,x):
    mapping={v['d_id']:i for i,v in x['vs'].items()}
    state={}
    for e in records(d/'events-D.jsonl.gz'):
        if e['event']!='forward_state':continue
        rid=mapping.get(e['request'].split('-0-')[0])
        if rid is not None and e['done']+e['n']==x['rqs'][rid]['n']:
            state[rid,e['rank']]=e
    rows=[]
    for obj in read(d/a/'extra.json'):
        i,j=obj['test'],obj['ref']
        u=x['rqs'][i]
        if x['cfg'].get('repair') and not u['k']:continue
        assert x['rqs'][j]['d']==u['n']
        for k in (0,1):
            s=state[i,k];t=state[j,k]
            assert s['done']==t['done'] and s['n']==t['n']
            assert len(s['current'])==3 and len(s['history'])==s['done']//2048
            assert all(s['history']) and all(s['current']) and s['current']==s['previous']
            rows.append(dict(arm=a,request=i,rank=k,turn=u['k'],n=u['n'],d=u['d'],
                cut=u['cut'],before_tail=s['done'],attention=len(s['history']),
                matched_pages=sum(l==r for l,r in zip(s['history'],t['history'],strict=True)),
                matched_state=sum(l==r for l,r in zip(s['current'],t['current'],strict=True)),
                count=obj['n'],different=len(obj['disagree'])))
    return rows


def run():
    rows=[]
    for d in batches():
        matches=[a for a in read(d/'D.json')['arms'] if
                 any(read(d/a/'config.json').get(k) for k in ('boundary','repair'))]
        if not matches:continue
        data=load(d)
        for a in matches:rows.extend(verify(d,a,data[a]))
    assert all(v['matched_pages']==v['attention'] and v['matched_state']==3
               and not v['different'] for v in rows if v['arm'] in ('checkcut','checkborrow'))
    write(ROOT/'study/boundary-check.csv',rows)
    print(len(rows),'rank comparisons',sum(v['count'] for v in rows if not v['rank']),'output positions')


if __name__=='__main__':
    run()
