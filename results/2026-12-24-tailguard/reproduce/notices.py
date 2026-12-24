"""Classify public harness feedback without storing user or tool text.
The prefixes identify SWE-agent's stock feedback templates, not generated answers.
"""
from render_audit import checked
from pathlib import Path
import argparse,urllib.parse,sys,json,csv,concurrent.futures,collections,re

def classify(txt):
    lo=txt.lower().strip()
    if lo.startswith('your last output did not use any tool calls'):return 'tool_required'
    if lo.startswith('your action could not be parsed properly'):return 'parse_error'
    if 'shellcheck' in lo or 'syntax error' in lo:return 'shell_format'
    if 'function call' in lo and ('invalid' in lo or 'argument' in lo):return 'invalid_call'
    if 'tool call' in lo and ('invalid' in lo or 'missing' in lo or 'error' in lo):return 'tool_feedback'
    if 'blocklist' in lo or 'blocked action' in lo or 'not allowed' in lo:return 'restricted_action'
    return 'other'

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('repo',type=Path);ap.add_argument('out',type=Path);ap.add_argument('assets',type=Path)
    ap.add_argument('--fetch',action='store_true')
    args=ap.parse_args()
    repo=args.repo.resolve();sys.path.insert(0,str(repo))
    from pd_kv_transfer_opt.workloads import swe_pro_rdma as swe
    cfg=json.loads((repo/swe.SELECTION).read_bytes())
    keep=collections.defaultdict(dict)
    with (args.out/'views.csv').open(encoding='utf-8') as f:
        for row in csv.DictReader(f):
            if row['last_role']=='user' and int(row['turn'])>0:
                keep[row['session']][int(row['turn'])]=row
    def one(s):
        spec=cfg['sessions'][int(s.split('-')[-1])]
        url=cfg['source_base']+urllib.parse.quote(spec['source_key'])
        source=json.loads(checked(args.assets/(s+'.traj'),url,spec['sha256'],args.fetch))
        trace=source['trajectory'];ans=[]
        for i,item in keep[s].items():
            k=trace[i]
            msg=list(swe.visible_messages(k['query']))[-1]
            assert msg['role']=='user'
            txt=msg.get('content','')
            kind=classify(txt)
            if kind=='other':
                # Keep only a finite dictionary of format labels from unclassified messages.
                words='|'.join(sorted(set(re.findall(r'\b(?:invalid|argument|tool|call|empty|response|missing|failed|error|format|parse|rejected|json|command|stderr|shell|timeout|allowed|attempt|execution|files)\b',txt.lower()))))
            else:words=''
            a=trace[i-1].get('action')
            ans.append(dict(session=s,turn=i,id=s+'-'+str(i),kind=kind,chars=len(txt),labels=words,
                        prev=item['prev_role'],model=source.get('info',{}).get('swe_agent_version',''),
                        prior_empty=int(not a),prior_output_valid=int(item['prior_output_valid']),
                        prior_observation_chars=len(trace[i-1].get('observation') or '')))
        print(s,len(ans),dict(collections.Counter(o['kind'] for o in ans)),flush=True)
        return ans
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        ans=[e for z in pool.map(one,sorted(keep)) for e in z]
    assert len(ans)==55
    with (args.out/'notices.csv').open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(ans[0]),lineterminator='\n');w.writeheader();w.writerows(ans)

if __name__=='__main__':main()