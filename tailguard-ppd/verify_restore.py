"""Recheck the host-hit counterexample before forcing the target token.

Full attention and Mamba checkpoints are compared at the last prompt chunk
immediately before _model_forward. No raw prompt, chosen token or tensor needed.
"""
from collections import defaultdict
import json
from evidence import ROOT,batches,records,read,serialize


def compare(folder,arm):
    body=[r for r in records(folder/arm/'client.jsonl.gz') if 'id' in r]
    pairs=read(folder/arm/'extra.json')
    final=next(e for e in pairs if e['test'].endswith('swe-05-82'))
    lookup={v['d_id']:v['id'] for v in body}
    snap={}
    get={}
    schedule={}
    prior={}
    readback={}
    for e in records(folder/'events-D.jsonl.gz'):
        i=lookup.get(e.get('request','').split('-0-')[0])
        k=e.get('rank')
        if e['event']=='state_get':
            get[i,k]=e
        elif e['event']=='forward_state':
            if e['done']+e['n']==79369:
                snap[i,k]=e
        elif e['event']=='state_page' and e['boundary']==77824:
            if e['phase']=='read':readback[i,k,e['group']]=e
            if e['phase']=='write':prior[i,k,e['group']]=e
        elif e['event']=='schedule':
            for r in e['scheduled']:
                name=lookup.get(r.split('-0-')[0])
                if name==final['test'] and name not in schedule:
                    schedule[name]=e.get('sync_load')
    i,j=final['test'],final['ref']
    by_rank=[]
    for k in range(2):
        t,u=snap[i,k],snap[j,k]
        assert t['done']==u['done']==77824 and t['n']==u['n']==1545
        assert len(t['history'])==len(u['history'])==38
        assert t['current']==t['previous'] and u['current']==u['previous']
        assert t['copy_n']==u['copy_n']==60
        h=get[i,k]
        assert h['count']==23 and not h['failures']
        assert all(readback[i,k,g]['digest']==prior[j,k,g]['digest'] for g in range(4))
        wrong=[p for p,(a,b) in enumerate(zip(t['history'],u['history'])) if a!=b]
        bad=[p+1 for p,(a,b) in enumerate(zip(t['current'],u['current'])) if a!=b]
        by_rank.append(dict(rank=k,checked_attention=38,attention_differences=wrong,
            state_groups_different=bad,checkpoint_hash_after_read_matches=True,
            bytes=h['bytes'],objects=h['count'],get_done_before_forward=h['ts_ns']<t['ts_ns'],
            event_delta_ms=(t['ts_ns']-h['ts_ns'])/1e6))
    return dict(arm=arm,request=i,explicit_sync_load=schedule[i],ranks=by_rank,
                different=len(final['disagree']),tokens=final['n'],zeros=final.get('zeros'))


def verify(base=ROOT):
    results={}
    for d in batches(base):
        for a in read(d/'D.json')['arms']:
            if a in ('checkm','checkfix'):
                results[a]=compare(d,a)
    for a,r in results.items():
        assert r['tokens']==66
        if a=='checkm':
            assert r['different']==66 and r['zeros']==66
            assert all(t['attention_differences']==list(range(18,38)) and
                       t['state_groups_different']==[1,2,3] and not t['get_done_before_forward']
                       for t in r['ranks'])
        else:
            assert r['explicit_sync_load'] and not r['different'] and not r['zeros']
            assert all(not t['attention_differences'] and not t['state_groups_different']
                       and t['get_done_before_forward'] for t in r['ranks'])
    serialize(base/'study'/'restore.json',results)
    return results


if __name__=='__main__':
    print(json.dumps(verify()))
