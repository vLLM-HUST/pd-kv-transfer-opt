"""Rerun greedy probes to measure log-probability gaps at first disagreement.

Candidates are compared only when the entire prefix is identical. The archive
stores distances and ranks, not words, token IDs, logits or top-k strings.
"""
import asyncio
import hashlib
import json
import sys

from ride_ppd.common import ROOT, CFG, now
from ride_ppd.client import session, sig, start, status, URL
from ride_ppd.evidence import pack
from ride_ppd.workload import synthetic
from sampling_check import lcp
from run import logs,gather


async def one(c,arm,g,i,delta):
    rid=f"{arm}-{g}-{i}"
    wire=g=="wire"
    clock=now()
    x=dict(id=rid,arm=arm,sid=rid,turn=1,history=0,n=len(delta),y=128,until=clock+120_000_000_000,
           lane=i%2,local=not wire,micro="",audit=wire)
    o=dict(model=CFG["served"],prompt=delta,max_tokens=128,temperature=0,seed=533868983+1009*i+1,
           ignore_eos=True,return_token_ids=True,stream=True,stream_options=dict(include_usage=True),
           logprobs=5,return_tokens_as_token_ids=True,ppd=x,cache_salt=hashlib.sha256(rid.encode()).hexdigest())
    ids=[]; tops=[]; selected=[]
    async with c.post(URL+"/v1/completions",json=o) as r:
        r.raise_for_status()
        async for line in r.content:
            if not line.startswith(b"data:"):
                continue
            buf=line[5:].strip()
            if buf==b"[DONE]":
                break
            payload=json.loads(buf)
            assert "error" not in payload
            for part in payload.get("choices",[]):
                tokens=part.get("token_ids") or []
                if tokens:
                    ids.extend(tokens)
                    lp=part["logprobs"]
                    selected.extend(lp["tokens"])
                    tops.extend(lp["top_logprobs"])
    assert len(ids)==len(tops)==len(selected)==128
    for token,cs in zip(selected,tops):
        assert token in cs and cs[token]>=max(cs.values())-1e-5
    record=dict(id=rid,group=g,index=i,prompt=sig(delta),answer=sig(ids),n=len(delta),
                out=len(ids),begin=clock,end=now())
    return record,ids,selected,tops


def compare(a,b):
    u,x,xx,tx=a
    v,y,yy,ty=b
    assert u["prompt"]==v["prompt"]
    j=lcp(x,y)
    # The logit distribution at token j also sees an identical input prefix.
    steps=range(min(j+1,len(x)))
    peak=max(abs(tx[k][xx[k]]-ty[k][yy[k]]) for k in steps)
    data=dict(a=u["group"],b=v["group"],index=u["index"],prefix=j,
              first_abs_logp=abs(tx[0][xx[0]]-ty[0][yy[0]]),max_abs_top_logp=peak)
    if j!=len(x):
        def side(tops,want,other):
            assert want!=other
            if other not in tops:
                return [None,None]
            return [1+sum(v>tops[other]+1e-6 for v in tops.values()),tops[want]-tops[other]]
        data["a_rank"],data["a_gap"]=side(tx[j],xx[j],yy[j])
        data["b_rank"],data["b_gap"]=side(ty[j],yy[j],xx[j])
    return data


async def run(arm):
    d=ROOT/"out"/arm
    d.mkdir(parents=True)
    xs=synthetic("small_tiny",6,533868983)[:16]
    off=logs()
    groups={}
    rows=[]
    async with session() as c:
        await start(c,arm,"probe",0)
        for g in ("solo","batch","wire"):
            results=[]
            width=2 if g=="solo" else len(xs)
            for j in range(0,len(xs),width):
                batch=await asyncio.gather(*(one(c,arm,g,i,xs[i][2][0][0]) for i in range(j,j+width)))
                results.extend(batch)
            rows.extend(x[0] for x in results)
            groups[g]=results
            print(g,len(results),flush=True)
        st=await status(c)
    margins=[]
    for a,b in [("solo","batch"),("solo","wire"),("batch","wire")]:
        group=[compare(x,y) for x,y in zip(groups[a],groups[b],strict=True)]
        margins.extend(group)
        errs=[x for x in group if x["prefix"]<128]
        print(a,b,"diverged",len(errs),"gap pairs",[(x["a_gap"],x["b_gap"])for x in errs],flush=True)
    pack(d,rows,gather(off,arm),dict(arm=arm,status=st,measures=margins))
    (d/"done").write_text("ok\n")


if __name__=="__main__":
    asyncio.run(run(sys.argv[1]))
