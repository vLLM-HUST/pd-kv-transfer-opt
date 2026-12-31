"""Diagnose the 29-token greedy disagreement with an all-D fixed-boundary control."""
import asyncio
from array import array
import sys
from capture import begin,save
from exercise import Run,text
from ride_ppd.client import session,submit

class Constraint:
    def __init__(self,cli,token):
        self.cli,self.token=cli,token
    def post(self,*a,**kw):
        kw['json']['allowed_token_ids']=[self.token]
        return self.cli.post(*a,**kw)

async def experiment(arm):
    async with session() as cli:
        r=Run(cli,arm)
        case=await begin(cli,arm,'probe')
        ids=text(29,3*78+1)
        scores=[]
        aliases={}
        async def get(sid,k,prompt,h,local,lane):
            rid=f'{arm}-{sid}-{k}'
            row,y,ts,top=await submit(cli,arm,rid,sid,k,h,prompt,8,77,temp=0,local=local,
                                      lane=lane,audit=True,logprobs=True,timeout=180)
            r.rows.append(dict(row,group='split',session=None))
            r.ts[rid]=array('Q',ts)
            vals=sorted(((aliases.setdefault(tok,len(aliases)),lp) for tok,lp in top.items()),
                        key=lambda pair:-pair[1])
            scores.append(dict(rid=rid,ranked=vals,answer=row['answer']))
            print(rid,vals[:3],flush=True)
        for lane in range(4):
            await get(f'unsplit{lane}',1,ids,[],True,lane)
            await get(f'wire{lane}',1,ids,[],False,lane)
            # Materialize positions [0,28) on D. Force only the known 29th
            # INPUT, then issue exactly the one-token forward used on a handoff.
            r.cli=Constraint(cli,ids[-1])
            _,forced=await r.one(f'split{lane}',1,ids[:-1],1,True,True,lane,True)
            r.cli=cli
            assert forced==ids[-1:]
            await get(f'split{lane}',2,[],ids,True,lane)
        await save(cli,case,r.rows,r.ts,op='numerical',scores=scores)
        (case[0]/'done').write_text('ok\n')
if __name__=='__main__':asyncio.run(experiment(sys.argv[1]))
