"""Reproduce the matched 30-session comparison without access to prompts."""
from collections import Counter
from statistics import mean
import gzip,json
from evidence import load,ROOT,read,records,write,serialize,quant
from analyze import summary,verify_plan,route_check,rebuild,profile_tables
from session_audit import audit
from tempfile import TemporaryDirectory
from pathlib import Path


OLD={'pd':('mixNoBarrier','mcpd'),'static':('coldStatic','mcst'),'dynamic':('mixCold','mcdy')}


def classify(r):
    delta=r['p']+r['d']-r['append']
    if not r['k']:return 'first'
    if r['p_samples']>1:return 'repeat_P'
    if r['ctx']==2410 and r['append']==23729:return 'edited'
    if delta==0:return 'exact'
    if r['ctx']//2048*2048==r['n']-r['p']-r['d']:return 'aligned'
    if not r['local']:return 'shorter_P_hit'
    if r['fa']>=r['ctx']//2048*2048 and r['ssm']<r['ctx']//2048*2048:return 'state_shorter_in_HBM'
    return 'shorter_D_hit'


def numerical_checks(base):
    def positions(batch,arm):
        return {r['test'][len(arm):]:r for r in read(base/'raw'/batch/arm/'extra.json')}
    original=positions('scNumerics','checkSc1')
    cold=positions('scControls','checkScMiss')
    split=positions('scControls','checkScSplit')
    final=positions('scFinalChecks','checkScFixed')
    packed=positions('scPackedChecks','checkPack')
    assert set(cold)==set(split)==set(final) and set(cold)<=set(packed)<=set(original)
    assert sum(r['n'] for r in cold.values())==539
    assert sum(len(set(r['disagree'])&set(split[i]['disagree']))for i,r in cold.items())==2
    for i,r in cold.items():
        assert all(t[i]['reference_sha']==r['reference_sha'] for t in (original,split,final))
        assert all(t[i]['pre_force_sha']==r['pre_force_sha'] for t in (original,final))
    for i,r in packed.items():
        assert r['pre_force_sha']==original[i]['pre_force_sha']
    full=positions('scPackedChecks','checkPackFull')
    ref=positions('scFinalChecks','checkScFinal')
    assert set(full)==set(ref)
    assert all(r['pre_force_sha']==ref[i]['pre_force_sha'] for i,r in full.items())


def collect(new,base=ROOT):
    numerical_checks(base)
    plan={}
    old={m:load(base/'raw'/p)[a]for m,(p,a)in OLD.items()}
    fresh={}
    checks={}
    grid=base/'raw/scPackedGrid'
    hashes={n:read(grid/(n+'.json'))['hash_at_export'] for n in 'PD'}
    overlays={n:read(grid/(n+'-overlay.json'))for n in 'PD'}
    for folder in new:
        path=base/'raw'/folder
        for n in 'PD':
            assert read(path/(n+'.json'))['hash_at_export']==hashes[n]
            assert read(path/(n+'-overlay.json'))==overlays[n]
            assert all(e.get('packed') and 'hashes' not in e
                       for e in records(path/f'events-{n}.jsonl.gz')
                       if e['event'] in ('session_put','session_get') and e['bytes'])
        rows,_=audit(path)
        checks.update({v['id']:v for v in rows})
        for arm,x in load(path).items():
            c=x['cfg']
            assert c['cache_v2'] and c['mode'] not in fresh
            fresh[c['mode']]=x
    assert set(old)==set(fresh)
    with gzip.open(base/'prefixes.json.gz')as f:
        audit_lcp={(r['lane'],r['turn']):r for r in json.load(f) if r['window']=='window'}
    detail=[]
    scores=[]
    for m in OLD:
        before,after=old[m],fresh[m]
        fields='design reserve phase original rate mode start_from threshold consumer_graph batched_budget store align_file wt wp hint'.split()
        assert all(before['cfg'][k]==after['cfg'][k] for k in fields)
        lookup={}
        for seq,x in enumerate((before,after)):
            c=x['cfg'];a=c['arm']
            verify_plan(a,x,plan)
            if m=='dynamic':
                with TemporaryDirectory() as d:
                    done={}
                    tables=profile_tables(base,done)
                    matched={k:v for k,v in tables.items()if k[0]==c['profile'] and done[k]<c['origin']}
                    if seq:
                        assert len(matched)==8 and all(r['cache_v2']for r in matched.values())
                        assert all(v['why']!='missing'for v in x['vs'].values())
                    rebuild(Path(d),matched)
                    route_check(x,Path(d))
            s=summary(a,x,'main')
            assert s['tokens']==13400 and s['done']==230 and s['peak']<=30
            assert s['D0_peak']<=15 and s['D1_peak']<=15
            print(a,*(round(s[k],4)for k in 'tokens seconds tps ttft_ms tpot_ms itl_p99 req200 bytes p d'.split()))
            s['version']='fixed' if seq else 'previous'
            s['work_extra']=s['p']+s['d']-sum(r['append']for r in x['rqs'].values())
            s['vs_previous_pct']=100*(s['tps']/scores[-1]['tps']-1) if seq else None
            scores.append(s)
            for i,r in x['rqs'].items():
                v=x['vs'][i]
                assert r['n']==r['ctx']+r['append']
                key=(r['lane'],r['k'])
                if r['k']:
                    observed=audit_lcp[key]
                    assert observed['common']==r['ctx'] and observed['current']==v['digest']
                signature=(v['digest'],v['target_sha'],v['decode'],v['features']['gap'])
                if not seq:
                    lookup[key]=(signature,r,i)
                    continue
                sig,b,prev_id=lookup[key]
                assert signature==sig
                rec=checks[i]
                delta=b['p']+b['d']-b['append']
                detail.append(dict(mode=m,request=i[len(a)+1:],before_id=prev_id,
                    previous_p=b['p'],previous_d=b['d'],previous_extra=delta,
                    previous_reason=classify(b),previous_fa=b['fa'],previous_ssm=b['ssm'],
                    previous_bytes=b['bytes'],previous_local=b['local'],**rec,
                    current_local=r['local'],saved_positions=delta-rec['extra'],
                    ttft_ms=r['ttft_ms'],previous_ttft_ms=b['ttft_ms']))
    for s in scores:
        pd=next(r for r in scores if r['version']==s['version']and r['mode']=='pd')
        s['vs_PD_pct']=100*(s['tps']/pd['tps']-1)
    for m in OLD:
        print(m,Counter((v['transition'],v['reason']) for v in detail if v['mode']==m))
    assert len(detail)==690
    write(base/'study/session/paired.csv',detail)
    serialize(base/'study/session/scores.json',scores)
    return detail,scores


if __name__=='__main__':
    import sys
    collect(sys.argv[1:] or ['scPD','scPackStatic','scDynamic'])
