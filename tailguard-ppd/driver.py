"""Run paired arms on the archived 30 SWE sessions. No prompt content is logged."""
import asyncio
import argparse
import hashlib
from collections import Counter
from itertools import islice
from pathlib import Path
import time
import os
import json
import aiohttp
from contextlib import contextmanager

from replay import digest, history, record, ROOT, MODEL
from policy import features, Route
from placement import Live,landing
from delayed import Delayed


IDS = [16,29,17,14,20,25,12,15,4,21,9,5,23,10,30,24,28,19,1,7,2,31,6,26,8,11,18,3,27,0]


@contextmanager
def local_phase(action):
    """For an isolated single client suite on this server, outside warmup."""
    path=ROOT/'local_phase'
    assert not path.exists()
    if action=='native':
        yield
        return
    assert action in ('separate','gate','pipeline','priority','small')
    pending=path.with_suffix('.pending')
    with pending.open('x') as f:f.write(action)
    pending.replace(path)
    try:
        yield
    finally:
        assert path.read_text()==action
        path.unlink()


class Reservation:
    """FCFS D admission, inclusive of all in-service and receiving sequences.

    Keep the arrival, P completion and response clocks independent of D admission.
    Charge one attention page per 2048 positions, and room for three recurrent
    groups (an old state, a current state and a transient page per group).
    This is an admission estimate, not measured allocation.
    """
    def __init__(self, budget):
        self.budget=budget
        self.used=0
        self.lock=asyncio.Lock()
        self.changed=asyncio.Event()

    async def reserve(self,row):
        need=(row['input_tokens']+row['target_tokens']-1+2047)//2048+9
        assert need<=self.budget
        row.update(d_eligible=time.time_ns(),reserve=need)
        async with self.lock:
            while self.used+need>self.budget:
                self.changed.clear()
                await self.changed.wait()
            self.used+=need
            row['in_use']=self.used
        return need

    def release(self,n):
        self.used-=n
        assert self.used>=0
        self.changed.set()


def cases(salt, start_from="window"):
    assert start_from in ("window","origin","next5")
    sessions = {int(s['session'][-2:]):s for s in json.loads((ROOT/'intervals.json').read_text())}
    plan = []
    for j,i in enumerate(IDS):
        s = dict(sessions[i])
        s['warmup'] = s['warmup'] if start_from!="origin" and j<12 else 0
        assert s['decode'] == 'D'+str(j%2)
        count=8 if j<20 else 7
        if start_from=='next5':
            s['warmup']+=count
            count=5
        turns = list(islice(history(s), count))
        assert len(turns)==count and all(len(turn[2])>0 for turn in turns)
        seq, prev = [], []
        for k,turn in enumerate(turns):
            t,x,y,g = turn
            sha = digest(x)
            if salt is not None:
                x[1] = salt
            info = features(x, prev, y)
            info.update(lane=j, original=sha, gap=g, turn=t)
            seq.append((turn,info))
            prev = x+y
        plan.append((s['session'], s['decode'], seq))
    assert len(plan)==30 and sum(len(e[2]) for e in plan)==(150 if start_from=='next5' else 230)
    return plan


async def request(client,name,decode,turn,k,info,route,guard=None,cache_salt=None,live=None,
                  checkpoint='none',prior=0,cache=None,cold_apc=False):
    t,ids,out,_ = turn
    rid = f"{name}-{t}"
    row = dict(id=rid,decode=decode,input_tokens=len(ids),target_tokens=len(out),
               digest=digest(ids),target_sha=digest(out),start=time.time_ns(),tokens=[],k=k,features=info,**route)
    reserved=0
    try:
        if isinstance(live,Delayed):
            assert guard and not route
            reserved=await guard.reserve(row)
            row['reserved']=time.time_ns()
            route=await live.admit(k,info,decode)
            row.update(route)
        base = dict(model=MODEL,prompt=ids,temperature=0,ignore_eos=True,
                    return_token_ids=True,teacher_forcing_request_id=rid)
        if cache_salt is not None:
            base['cache_salt']=cache_salt+(f':cold-apc:{k}' if cold_apc else '')
        params = None
        options={}
        if checkpoint!='none':
            from checkpoint import plan as exact_plan
            assert cache_salt
            options=exact_plan(cache_salt+':'+name,ids,info['context'],prior if k==1 or checkpoint=='all' else 0,
                               not k or checkpoint=='all')
            row.update({k:v for k,v in options.items() if k.endswith('_end')})
        cut=route.get('cut')
        borrow=route['why']=='borrow'
        repair=route['why'] in ('repair','borrow')
        if cut is not None:
            assert not route['local'] and cut==landing(len(ids))
        if repair:
            assert cut and k==1 and info['context']>=cut
        if cache is not None:
            assert cache_salt and not options and not cut
            p_options,options=cache.plan(cache_salt+':'+name,ids,out,not route['local'],row)
        if not route['local']:
            params = dict(do_remote_decode=True,do_remote_prefill=False,remote_engine_id=None,
                          remote_block_ids=None,remote_host=None,remote_port=None)
            if cache is not None:params.update(p_options)
            if repair:params['borrow_at' if borrow else 'repair_end']=cut
            # The P worker removes the last prompt element. On a split the
            # extra element is the known next input, not a generated output.
            dummy = ids[cut:cut+1] if cut else out[:1]
            prefill = dict(base,max_tokens=1,min_tokens=1,stream=False,kv_transfer_params=params,
                           teacher_forcing_token_ids=dummy)
            if cut:
                prefill['prompt']=ids[:cut if repair and not borrow else cut+1]
                row['p_digest']=digest(prefill['prompt'])
            async with client.post("http://"+os.environ["PILOT_P_HOST"] + (":44871" if decode=="D0" else ":44872")+"/v1/completions",json=prefill) as resp:
                resp.raise_for_status()
                reply = await resp.json()
                row["p_end"] = time.time_ns()
                assert reply["choices"][0]["token_ids"] == dummy
                row["p_id"] = reply["id"]
                params = reply["kv_transfer_params"]
                assert params["pilot_ticket"]
                if cut:
                    assert list(map(len,params['remote_block_ids']))==[cut//2048,1,1,1]
                    params['prefix_boundary']=cut
                    if repair:params['repair_end']=cut
        url = f"http://127.0.0.1:{45871+int(decode[1])}/v1/completions"
        if route.get('whole_site')=='P':
            assert route['local'] and params is None
            url="http://"+os.environ["PILOT_P_HOST"] + (":44871" if decode=="D0" else ":44872")+"/v1/completions"
        payload = dict(base,max_tokens=len(out),min_tokens=len(out),stream=True,
                       teacher_forcing_token_ids=out)
        if options:
            assert 'resume_end' not in options or route['local']
            params={**(params or {}),**options}
        if params is not None:
            payload['kv_transfer_params']=params
        if guard is not None and not reserved:
            reserved=await guard.reserve(row)
        row["d_submit"] = time.time_ns()
        generated = []
        async with client.post(url,json=payload) as resp:
            resp.raise_for_status()
            async for line in resp.content:
                if not line.startswith(b"data: ") or line.strip()==b"data: [DONE]":
                    continue
                msg = json.loads(line[6:])
                if "error" in msg:
                    raise RuntimeError("engine stream error")
                row["d_id"] = msg["id"]
                for choice in msg["choices"]:
                    chunk = choice.get("token_ids") or []
                    if chunk and not row["tokens"] and live:
                        t=live.first(info["lane"],k)
                        if t is not None:row["notice"]=t
                    row["tokens"].extend([time.time_ns()]*len(chunk))
                    generated.extend(chunk)
        if generated != out:
            raise ValueError(("target mismatch",len(generated),len(out)))
        if cache is not None:cache.commit(p_options,options)
        row["state"]="done"
        if live:
            t=live.finish(info["lane"],k)
            if t is not None:row["finished"]=t
        return row
    except asyncio.CancelledError:
        row["state"]="unfinished"
        raise
    except Exception as exc:
        row.update(state="failed",error=type(exc).__name__)
        raise
    finally:
        if reserved:
            guard.release(reserved)
        row["end"]=time.time_ns()
        record(row)


def make_client(total=420):
    key=(ROOT/'api.key').read_text().strip()
    return aiohttp.ClientSession(headers={'Authorization':'Bearer '+key},
        connector=aiohttp.TCPConnector(force_close=True,limit=100),
        read_bufsize=8*1024**2,timeout=aiohttp.ClientTimeout(total=total))


def runtime():
    """Public engine settings only. The actual rate is taken from each sender."""
    graphs=[];budgets=[]
    for inst in ('D0','D1'):
        argv=json.loads((ROOT/(inst+'.json')).read_text())
        graphs.append(json.loads(argv[argv.index('--compilation-config')+1]))
        budgets.append(int(argv[argv.index('--max-num-batched-tokens')+1]))
    assert graphs[0]==graphs[1] and budgets[0]==budgets[1]
    v=dict(consumer_graph=graphs[0],batched_budget=budgets[0])
    if (ROOT/'deployment.json').is_file():
        v['overlay']=json.loads((ROOT/'deployment.json').read_text())
    return v


async def run(a):
    assert not (ROOT/'local_phase').exists()
    if a.checkpoint!='none':
        assert a.original and a.mode in ('static','all_d') and a.design=='cold'
        if a.checkpoint=='all':assert a.phase in ('separate','pipeline')
        else:assert a.mode=='static'
    whole=a.mode in ('replicas','mirror','whole_p')
    if a.fresh_turns:
        assert a.original and a.mode=='whole_p' and a.design=='probe' and a.arm.startswith('check')
    if whole:
        assert a.design in ('cold','probe') and a.phase in ('native','separate') and a.reserve
    if a.phase in ('pipeline','priority','small'):
        assert not whole and a.design in ('cold','probe','warm','smoke')
    elif a.phase!='native' and not whole:
        assert a.mode=='all_d' or (a.mode in ('boundary','static') and a.design!='cold')
    d=ROOT/'out'/a.arm
    d.mkdir(parents=True,exist_ok=False)
    plan = cases(None if a.original else a.salt,a.start_from)
    if a.design=='smoke':
        plan=[(s,side,t[:3]) for s,side,t in plan[:4]]
    if a.design=='probe':
        plan=[(s,side,t[:3]) for j,(s,side,t) in enumerate(plan) if j in (0,1,8,11)]
    out=d/'client.jsonl'
    os.environ['PILOT_LOG']=str(out)
    async with make_client() as client:
        router=Route(a.mode,ROOT/a.profile,a.wt,a.wp,a.hint,a.threshold)
        live=Live(a.mode,a.seed) if a.mode in Live.methods else None
        if a.mode in Delayed.methods:
            assert a.phase=='pipeline' and a.rate==1 and a.design=='cold' and a.reserve
            live=Delayed(a.mode)
        metadata=dict(vars(a),version=7,origin=router.start,align_file=(ROOT/'align_local').exists(),
                      store=(ROOT/'d_store_policy').read_text().strip() if (ROOT/'d_store_policy').is_file() else 'native')
        metadata.update(runtime())
        assert not (ROOT/'audit_pages').exists()
        metadata["source"]={f:hashlib.sha256((ROOT/f).read_bytes()).hexdigest() for f in
            ['driver.py','policy.py','placement.py','cohort.py','delayed.py','ppd_decision_engine.py'] if (ROOT/f).exists()}
        (d/'config.json').write_text(json.dumps(metadata,indent=2)+'\n')
        from session_cache import History
        if a.cache_v2:assert a.original and a.phase=='native' and a.mode in ('static','dynamic','pd')
        histories=[History() if a.cache_v2 else None for _ in plan]
        completed=[]
        gates={d:Reservation(a.reserve) if a.reserve else None for d in ('D0','D1','P0','P1')}
        async def issue(j,k):
            s,side,seq=plan[j]
            turn,info=seq[k]
            server=side
            if whole:
                role='P' if (a.mode=='whole_p' or info['lane']//2%2==int(a.mode=='replicas')) else 'D'
                server=role+side[1]
                decision=dict(local=True,why='replica',whole_site=role,executor=server)
            elif isinstance(live,Delayed):
                decision={}
            elif live:
                decision=live.decide(info,side,k)
            else:
                decision=router.decide(info,side,k)
            key=f'swe:{a.arm}:{a.salt}' if a.original else None
            if a.fresh_turns:key+=f':{j}:{k}'
            v=await request(client,a.arm+'-'+s,side,turn,k,info,decision,gates[server],cache_salt=key,live=live,cache=histories[j],
                            checkpoint=a.checkpoint,prior=seq[k-1][1]['input']-1 if k else 0)
            completed.append(v)
            if len(completed)%20==0:
                print(a.arm,len(completed),round((time.time_ns()-begin)/1e9,2),flush=True)
        async def follow(j,first):
            await asyncio.sleep(j//2*(0.7 if first==0 else 0.9))
            for k in range(first,len(plan[j][2])):
                if k>first:
                    await asyncio.sleep(plan[j][2][k][0][3])
                await issue(j,k)
        async def warm(j):
            await asyncio.sleep(j//2*0.7)
            await issue(j,0)
        begin=time.time_ns()
        record(dict(start_all=begin))
        if a.design in ('warm','smoke','probe'):
            await asyncio.gather(*(warm(j) for j in range(len(plan))))
            record(dict(warm_end=time.time_ns()))
            (d/'warm').touch()
            await asyncio.sleep(5)
            if a.hold:
                while not (d/'go').is_file():
                    await asyncio.sleep(.2)
            first=1
        else:
            first=0
        with local_phase(a.phase):
            z=time.time_ns()
            record(dict(window=z))
            await asyncio.gather(*(follow(j,first) for j in range(len(plan))))
        records=[v for v in completed if v['start']>=z]
        tokens=sum(len(v['tokens']) for v in records)
        secs=(max(v['end'] for v in records)-z)/1e9
        print(a.arm,len(records),tokens,secs,tokens/secs,Counter(v['why'] for v in records),
              'local',sum(v['local'] for v in records),flush=True)
        record(dict(closed=time.time_ns()))
        (d/'done').touch()


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('arm')
    p.add_argument('mode')
    p.add_argument('salt',type=int)
    p.add_argument('--design',choices=['cold','warm','smoke','probe'],default='warm')
    p.add_argument('--profile',default='profiles')
    p.add_argument('--original',action='store_true',help='Unchanged token IDs, new vLLM cache_salt per run')
    p.add_argument('--cache-v2',action='store_true')
    p.add_argument('--fresh-turns',action='store_true',help='No prefix reuse, P correctness reference only')
    p.add_argument('--rate',type=int,default=1,choices=(0,1,5,10),help='Expected shared sender rate, checked offline')
    p.add_argument('--start-from',choices=['window','origin','next5'],default='window')
    p.add_argument('--phase',choices=['native','gate','separate','pipeline','priority','small'],default='native')
    p.add_argument('--checkpoint',choices=['none','first','all'],default='none')
    p.add_argument('--threshold',default=512,type=int)
    p.add_argument('--wt',default=1.,type=float)
    p.add_argument('--wp',default=1.,type=float)
    p.add_argument('--hint',default=0,type=int)
    p.add_argument('--seed',default=0,type=int)
    p.add_argument('--hold',action='store_true')
    p.add_argument('--reserve',type=int,default=0,help='optional FIFO admission budget per D, in physical blocks')
    asyncio.run(run(p.parse_args()))
