"""Numerical tests at the four physical endpoints, including a simulated APC loss."""
import asyncio
from array import array
import json
import random
import sys
from capture import begin,save
from ride_ppd.client import session,submit
from ride_ppd.common import ROOT
from work import generate

async def probe(arm,short=False):
    seq,_=generate(ROOT,"W2")
    rows,ts,checks=[],{},[]
    async with session() as cli:
        run=await begin(cli,arm,"probe")
        async def send(sid,turn,h,delta,y,lane,local,loss=False):
            rid=f"{arm}-{sid}-{turn}"
            r,ids,times,_=await submit(cli,arm,rid,sid,turn,h,delta,y,77,temp=0,lane=lane,local=local,
                                      audit=True,micro="evict" if loss else "",timeout=180)
            assert r["ok"]
            rows.append(r)
            ts[rid]=array("Q",times)
            print(rid,lane,local,r["n"],r["out"],round((r["first"]-r["begin"])/1e6,2),flush=True)
            return rid,ids
        cases=[("localP",2,[True,True]),("localD",0,[True,True]),("pd",0,[False,False]),
               ("static",1,[False,True]),("otherP",3,[True,True]),("loss",1,[False,False]),("long",0,[False,True])]
        for sid,lane,path in (cases[:1] if short else cases):
            h=[]
            a=seq[3][2][0][0]
            for k,local in enumerate(path,1):
                delta=(a[:321] if sid!="long" else a+seq[4][2][0][0][:1171]) if k==1 else seq[32][2][0][0][:67]
                rid,ids=await send(sid,k,h,delta,16,lane,local,sid=="loss" and k==2)
                ref,cold=await send("cold"+sid+str(k),1,[],h+delta,16,lane,True)
                checks.append(dict(rid=rid,ref=ref,equal=sum(x==y for x,y in zip(ids,cold)),first=ids[0]==cold[0]))
                h+=delta+ids
        ev=await save(cli,run,rows,ts,checks=checks)
        print('checks',sum(z["equal"] for z in checks),len(checks)*16,'batches',sum(e["event"]=="batch" for e in ev))
        for e in ev:
            if e['event'] in ('step','repair','load') and 'cold' not in e['rid']:
                print(e,flush=True)
        (run[0]/"done").write_text("ok\n")

if __name__=="__main__":asyncio.run(probe(sys.argv[1],len(sys.argv)>2))
