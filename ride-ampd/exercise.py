"""Targeted correctness cases, device profiling, and fixed ShareGPT replay."""
import asyncio
import gzip
import hashlib
import json
import random
import sys
from array import array
from pathlib import Path

from capture import begin, save
from ride_ppd.client import session, submit
from ride_ppd.common import ROOT, now


def sample():
    data=gzip.decompress((ROOT/'private/share.gz').read_bytes())
    assert hashlib.sha256(data).hexdigest()=='a846846cddb1acbeed60719dc7f30de0c45a2f1053ed655f178c41ad0b3080d9'
    return json.loads(data)[:100]


def text(length,seed):
    rng=random.Random(seed)
    return [rng.randint(100,20000) for _ in range(length)]


class Run:
    def __init__(self,cli,arm):
        self.cli,self.arm=cli,arm
        self.rows=[]
        self.ts={}
        self.hist={}
        self.checks=[]

    async def one(self,sid,turn,delta,y,keep=False,local=True,lane=0,audit=False,
                  planned=None,seed=77,temperature=0,group='test',session_id=None):
        rid=f'{self.arm}-{session_id if session_id is not None else sid}-{turn}'
        h=self.hist.setdefault(sid,[])
        row,ids,times,_=await submit(self.cli,self.arm,rid,sid,turn,h,delta,y,seed,
                                    temp=temperature,planned=planned,local=local,lane=lane,
                                    micro='hold' if keep else '',timeout=1800,audit=audit)
        assert row['ok'] and len(ids)==y
        h.extend(delta)
        h.extend(ids)
        self.rows.append(dict(row,group=group,session=session_id))
        self.ts[rid]=array('Q',times)
        if len(self.rows)%40==0:print('completed',len(self.rows),flush=True)
        return row,ids

    async def probe(self):
        for index,(name,steps) in enumerate([
                ('switch',[(321,True,0),(23,False,0),(104,False,2),(17,True,0)]),
                ('other',[(127,False,3),(141,True,1),(29,False,1)]),
                ('edge',[(121,True,0),(129,False,2)]),
                ('subpage',[(29,False,1),(15,False,3)])]):
            for k,(n,local,lane) in enumerate(steps,1):
                delta=text(n,index*78+k)
                full=self.hist.get(name,[])+delta
                x,ids=await self.one(name,k,delta,8,k<len(steps),local,lane,True)
                ref,cold=await self.one(f'ref{index}k{k}',1,full,8,False,True,lane,True)
                result=dict(rid=x['id'],reference=ref['id'],equal=sum(a==b for a,b in zip(ids,cold)),
                            first=ids[0]==cold[0])
                print(result,flush=True)
                self.checks.append(result)

    async def replay(self):
        plan=sample()
        rng=random.Random(42)
        t=0.
        used=set()
        async def play(i,sid,seq,at):
            await asyncio.sleep(max(0.,(at-now())/1e9))
            for k,(delta,y) in enumerate(seq,1):
                await self.one(sid,k,delta,y,k<len(seq),planned=at if k==1 else None,
                               seed=42+i*1009+k,temperature=.8,group='share',session_id=i)
        jobs=[]
        for i,(sid,seq) in enumerate(plan):
            key=sid if sid not in used else f'{sid}-{i}'
            used.add(sid)
            t+=rng.expovariate(1)
            jobs.append(play(i,key,seq,self.origin+round(t*1e9)))
        await asyncio.gather(*jobs)
        assert len(self.rows)==452 and sum(x['out'] for x in self.rows)==124713

    async def run(self,op):
        mode=op if op in ('ampd','pd','static') else 'probe'
        if op=='pressure':mode='ampd'
        case=await begin(self.cli,self.arm,mode)
        self.origin=case[2]['origin']
        if op=='probe':await self.probe()
        elif op in ('ampd','pd','static'):await self.replay()
        else:
            from diagnostics import execute
            await execute(self,op)
        ev=await save(self.cli,case,self.rows,self.ts,checks=self.checks,op=op,**(dict(control="exact"+self.arm[5:]) if op=="probe" else {}))
        print('complete',op,len(self.rows),len(ev),flush=True)
        (case[0]/'done').write_text('ok\n')

async def main(op,arm):
    async with session() as cli:await Run(cli,arm).run(op)

if __name__=='__main__':asyncio.run(main(*sys.argv[1:]))
