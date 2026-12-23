from replay import ROOT, digest, history, record, run_one
import os, time, sys, json, aiohttp
from itertools import islice
import csv,asyncio
base=ROOT/'A'
path=base/'client.jsonl'
os.environ['PILOT_LOG']=str(path)
lanes=[[(16,20)],[(29,20)],[(17,20)],[(14,20)],[(20,20)],[(25,19)],[(12,20)],[(15,14),(5,7)],[(4,13),(9,7)],[(21,20)]]
salt = {'X':103, 'C':104, 'T':105, 'S':106, 'H':101, 'L':102, 'B':107, 'R':108, 'U':109}
def setup(a):
    sessions={int(s['session'][-2:]):s for s in json.loads((ROOT/'intervals.json').read_text())}
    plan={};rows=[]
    for j,lane in enumerate(lanes):
        for i,n in lane:
            s=sessions[i]; name=a+'-'+s['session'];d=s['decode'];assert d=='D'+str(j%2)
            turns=list(islice(history(s),n+1));assert len(turns)==n+1
            for k,(t,x,y,g) in enumerate(turns):
                sha=digest(x);x[1]=salt[a]
                rows.append([name+'-'+str(t),j,k,d,len(x),len(y),g,sha,digest(x),digest(y)])
            plan[i]=(name,d,turns)
    with (base/(a+'.csv')).open('w') as f:
        w=csv.writer(f);w.writerow(['id','lane','turn','decode','input','output','gap','original','sent','target']);w.writerows(rows)
    print('planned',a,len(rows),sum(x[5] for x in rows if x[2]),sum(x[4] for x in rows if not x[2]),max((x[6] for x in rows if x[2]>1),default=0),flush=True)
    return plan
async def run(a,plan):
    key=(ROOT/'api.key').read_text().strip()
    async with aiohttp.ClientSession(headers={'Authorization':'Bearer '+key},connector=aiohttp.TCPConnector(force_close=True,limit=100),read_bufsize=8*1024**2,timeout=aiohttp.ClientTimeout(total=210)) as client:
        record(dict(arm=a,warm_start=time.time_ns()))
        async def submit(i,k):
            name,d,turns=plan[i]
            try:await run_one(client,name,d,turns[k])
            except Exception as e:
                print("ERROR",name,k,type(e).__name__,flush=True)
                raise
        async def warm(i,j):
            await asyncio.sleep(j//2*.7)
            await submit(i,0)
        await asyncio.gather(*(warm(i,j) for j,i in enumerate(plan)))
        print('warmed',a,time.time(),flush=True);(base/(a+'.warm')).touch()
        await asyncio.sleep(5)
        if a in ("B","R"):
            while not (base/(a+".go")).is_file():
                await asyncio.sleep(.2)
        mode=(ROOT/'mode').read_text().strip()
        record(dict(arm=a,variant=mode))
        start=time.monotonic()
        record(dict(arm=a,window_start=time.time_ns()))
        async def follow(j,lane):
            await asyncio.sleep(j//2*.9)
            for i,n in lane:
                for k in range(1,n+1):
                    if k>1:await asyncio.sleep(plan[i][2][k][-1])
                    await submit(i,k)
        await asyncio.gather(*(follow(j,lane) for j,lane in enumerate(lanes)))
        record(dict(arm=a,closed=time.time_ns()))
        print('finished',a,time.monotonic()-start,flush=True)
        (base/(a+'.done')).touch()
if __name__=='__main__':
    a=sys.argv[1]
    if a not in 'HLBRU':
        n=1 if a=='C' else 2
        lanes=[[(lane[0][0],n)] for lane in lanes]
    with (base/(a+'.started')).open('x') as f:
        f.write(str(time.time_ns()))
    asyncio.run(run(a,setup(a)))
    if a=='U':
        (base/'finished').touch()
