"""RIDE Local Controller. The queues below are the authoritative admission queues."""
import argparse
import asyncio
from array import array
import hashlib
import json
import re
from urllib.parse import urlparse
from aiohttp import web, ClientSession, ClientTimeout, TCPConnector
from ride.sdk import PROTOCOL_VERSION, load_configuration
from .common import CFG, ROOT, NAME, IP, event, now, endpoint, BYTES
from .wire import handoff
from .policy import Coordinator, Model, reorder

def digest(ids):
    return hashlib.sha256(array('I',ids)).hexdigest()

def url(name):
    return endpoint(CFG['api'][name])+'/v1/completions'

def memory():
    return {j:json.loads((ROOT/'live'/j).read_bytes()) for j in ('D0','D1')}

class App:
    def __init__(self,c):
        self.c=c
        assert CFG==c['experiment']
        self.model=None
        if 'model_sha256' in c:
            raw=(ROOT/'model.json').read_bytes()
            assert hashlib.sha256(raw).hexdigest()==c['model_sha256']
            self.model=Model(json.loads(raw))
        self.active=set()
        self.errors=0
        self.reset('idle','probe')

    def reset(self,arm,mode):
        self.arm,self.mode,self.count=arm,mode,0
        self.co=Coordinator(CFG,self.model,mode)
        self.jobs={}
        self.owners={}
        self.busy={}

    async def setup(self, app):
        self.http=ClientSession(connector=TCPConnector(limit=0,keepalive_timeout=2.0),
                                timeout=ClientTimeout(total=1800))

    async def close(self, app):
        await self.http.close()

    async def get(self,r):
        c=self.c
        if r.path=='/identity':
            return web.json_response(dict(role=c['role'],id=c['id'],protocol_version=PROTOCOL_VERSION,
                                          configuration_sha256=c['_sha256']))
        if r.path=='/health':return web.json_response(dict(status='ok'))
        return web.json_response(dict(arm=self.arm,mode=self.mode,inflight=len(self.active),
            requests=self.count,errors=self.errors,pending={u:len(q) for u,q in self.co.q.items()},
            sessions=len(self.co.bind),model=c.get('model_sha256')))

    async def begin(self,r):
        b=await r.json()
        assert not self.active and not self.errors and not any(self.co.q.values())
        assert re.fullmatch(r'[A-Za-z0-9_-]+',b['arm']) and b['mode'] in self.c['modes']
        assert b['mode']!='ampd' or self.model
        self.reset(b['arm'],b['mode'])
        event('begin',self.arm,mode=self.mode,origin=b['origin'],config=self.c['_sha256'])
        return await self.get(r)

    def dispatch(self,j):
        q=self.co.q[j]
        if not q:return
        prev=self.busy.get(j)
        if prev and (not prev['can_overlap'] or j.startswith('D')):return
        stamp=now()
        use=self.model and self.mode in ('ampd','probe')
        t,decision=reorder(q,stamp,CFG['w'] if use else 1,CFG['ttft_ms'])
        event('pop',t['id'],worker=j,**decision)
        job=self.jobs[t['id']]
        self.busy[j]=job
        job['ready'].set_result(prev['release'] if prev else None)

    def release(self,j,job):
        if job['release'].is_set():return
        job['release'].set()
        if self.busy.get(j) is job:
            del self.busy[j]
            self.dispatch(j)

    async def serve(self,r):
        received=now()
        obj=await r.json()
        x=obj.pop('ppd')
        rid=x['id']
        assert self.arm==x['arm'] and rid not in self.active and len(obj['prompt'])==x['n']
        self.active.add(rid)
        try:
            return await self.forward(r,x,obj,received)
        except Exception as e:
            self.errors+=1
            event('error',rid,reason=type(e).__name__)
            raise
        finally:
            self.jobs.pop(rid,None)
            self.active.remove(rid)

    async def forward(self,r,x,obj,received):
        rid=x['id']
        n=x['n']
        seq=obj['prompt']
        assert obj['max_tokens']==x['y'] and n+x['y']<=CFG['seq_len']
        assert n<=CFG['batch_tokens'] and obj['stream'] and obj['return_token_ids']
        h=max(0,x['history']-1)
        key=obj['cache_salt']
        assert len(key)==64 and re.fullmatch('[a-f0-9]+',key)
        joined=digest(seq[:x['history']])
        if x['turn']>1:assert self.owners[key]==joined
        u=memory() if x['turn']==1 else {}
        t,info=self.co.admit(x,now(),u)
        j,d=info['worker'],info['dest']
        wire=j!=d
        assert not wire or h<n-1
        audit=self.mode=='probe' and x['audit']
        tag=dict(id=rid,sid=key,h=h,n=n,proof=digest(seq),history_proof=joined,
                 wire=wire,audit=audit,lo=h,hi=n-1,keep=x['micro']=='hold')
        obj['kv_transfer_params']={'ppd':tag}
        job=self.jobs[rid]=dict(ready=asyncio.get_running_loop().create_future(),
                                release=asyncio.Event(),can_overlap=False)
        self.count+=1
        t['enq']=now()
        self.co.q[j].append(t)
        event('route',rid,received=received,enq=t['enq'],turn=x['turn'],key=key,keep=tag['keep'],**info)
        self.dispatch(j)
        prev=await job['ready']
        try:
            if wire:
                # No history materialization or network traffic before dispatch.
                if h:
                    event('pull',rid,h=h,src=d,dst=j)
                    ack=await handoff(j,dict(id=rid,src=d,dst=j,lo=0,hi=h,
                                             sid=key,proof=joined,audit=audit))
                    assert ack['size']==h*BYTES
                if prev:await prev.wait()
                ptag=dict(tag,n=n-1,proof=digest(seq[:-1]),keep=False)
                p=dict(obj,prompt=seq[:-1],max_tokens=1,stream=False,
                       cache_salt=digest(list(rid.encode())),kv_transfer_params={'ppd':ptag})
                p.pop('stream_options',None)
                event('submit',rid,worker=j)
                job['can_overlap']=True
                self.dispatch(j)
                async with self.http.post(url(j),json=p) as ans:
                    ans.raise_for_status()
                    usage=(await ans.json())['usage']
                    assert usage['prompt_tokens']==n-1 and usage['completion_tokens']==1
                event('pdone',rid)
                self.release(j,job)
                ack=await handoff(d,dict(id=rid,src=j,dst=d,lo=h,hi=n-1,proof=ptag['proof'],audit=audit))
                assert ack['size']==(n-1-h)*BYTES
            else:
                assert not prev
                event('submit',rid,worker=d)
            event('dto',rid,worker=d)
            async with self.http.post(url(d),json=obj) as res:
                res.raise_for_status()
                out=web.StreamResponse(headers={'Content-Type':'text/event-stream'})
                await out.prepare(r)
                times=[]
                answer=[]
                async for line in res.content:
                    if line.startswith(b'data:') and line[5:].strip()!=b'[DONE]':
                        frame=json.loads(line[5:])
                        for z in frame.get('choices',[]):
                            tokens=z.get('token_ids') or []
                            if tokens:
                                assert len(tokens)==1
                                sent=now()
                                if not times:
                                    if wire:self.co.stats[j].observe(sent,sent-received)
                                    else:self.release(j,job)
                                else:self.co.stats[d].observe(sent,sent-times[-1])
                                times.append(sent)
                                answer.extend(tokens)
                    await out.write(line)
                assert len(times)==x['y']
                self.owners[key]=digest(seq+answer)
                event('feedback',rid,times=times,joined=self.owners[key])
                await out.write_eof()
                return out
        finally:
            self.release(j,job)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--configuration')
    ap.add_argument('--configuration-sha256')
    a=ap.parse_args()
    c=load_configuration(a.configuration,a.configuration_sha256,role='ppd')
    addr=urlparse(c['endpoint'])
    assert addr.hostname==IP
    ctrl=App(c)
    app=web.Application()
    app.on_startup.append(ctrl.setup)
    app.on_cleanup.append(ctrl.close)
    for path in ('/health','/status','/identity'):app.router.add_get(path,ctrl.get)
    app.router.add_post('/begin',ctrl.begin)
    app.router.add_post('/v1/completions',ctrl.serve)
    web.run_app(app,host=IP,port=addr.port,access_log=None)

if __name__=='__main__':main()
