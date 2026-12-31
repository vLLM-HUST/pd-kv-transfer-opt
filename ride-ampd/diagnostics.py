"""Controlled mechanism tests. Only the unforced ShareGPT run is a workload result."""
import asyncio
from exercise import text

H=(0,128,512,1024,1536,2112)
I=(8,12,16,24,32,48,64,96,128,160,192,200,208,256,512,1024,1920)
WIRE=(12,64,256,768,1536,2112)

async def calibration(r):
    async def cell(lane,h,n,label):
        key=f'{label}h{h}i{n}d{lane}'
        if h:
            await r.one(key,1,text(h-1,n+h),1,True,True,lane,group='seed')
        await r.one(key,2 if h else 1,text(n,n+h+1),1,False,True,lane,group=label)
    # Prime graph-specific first-use paths on both measured workers.
    # Independent identifiers avoid seeding any measured prefix.
    for n in I:
        await asyncio.gather(*(cell(j,0,n,'warmup') for j in range(2)))
    for h in H:
        for n in I:
            await asyncio.gather(*(cell(j,h,n-int(h>0),'fit') for j in range(2)))
    for h in (0,123,376,883,1780):
        for n in (11,21,39,79,143,196,235,419,714,1239,1701):
            await cell((n+h)%2,h,n,'holdout')
    for k,size in enumerate(WIRE+(37,169,622,1311)):
        label='linkfit' if size in WIRE else 'linktest'
        lane=(k%2)*3
        await r.one('up'+str(k),1,text(size,17),1,True,True,lane,group='seed')
        await r.one('up'+str(k),2,text(23,k),1,False,False,lane,group=label)
        await r.one('down'+str(k),1,text(size+1,k),1,False,False,lane,group=label)
    # Natural batch sizes 1..16 are observed during the ramp and drain.
    await asyncio.gather(*(r.one('decode'+str(i),1,text(32,i),48+i,False,True,0,
                                  group='decode') for i in range(16)))

async def ordering(r,short=False):
    # Build real waiting queues behind a real running forward. No synthetic
    # service times, patched clocks or replacement statistics.
    for j in (0,1):
        for local in (True,False):
            lane=3*j
            key=('d' if local else 'p')+str(j)
            sizes=[1900,1880,1730,18,22,26,20,13,19,1440]
            if short:
                sizes=[700 if local else 996]+([] if local else [21])+[1230,18,22,26,20,13,19,17,27]
            async def task(i,n):
                await asyncio.sleep(((.033 if local else .018) if short else .006)*i)
                await r.one(key+'x'+str(i),1,text(n,i),3,False,local,lane,group='order')
            await asyncio.gather(*(task(i,n)for i,n in enumerate(sizes)))

async def execute(r,op):
    if op=='profile':return await calibration(r)
    if op in ('order','short'):return await ordering(r,op=='short')
    if op=='overlap':
        async def pair(i):
            await asyncio.sleep(i*.026)
            if i==0:
                await r.one('ahead',1,text(1320,52),3,False,False,0,True,group=op)
            else:
                await r.one('hist'+str(i),2,text(28,i),4,False,False,0,True,group=op)
        for i in (1,2,3):
            await r.one('hist'+str(i),1,text(99+i,i),4,True,True,0,True,group=op)
        return await asyncio.gather(*(pair(i)for i in range(4)))
    if op=='concurrent':
        # Multiple history reads while the owning D is updating FULL graphs.
        # No port, runtime, SLO or artificial clock changes.
        for i,n in enumerate((128,223,532,319,131,507,169,181,267,304)):
            await r.one('fetch'+str(i),1,text(n,i),2,True,True,0,False,group=op)
        async def reader(i):
            await asyncio.sleep(1.+i*.044)
            await r.one('fetch'+str(i),2,text(16+i,i+109),3,False,False,(i%2)*2,True,group=op)
        await asyncio.gather(*(r.one('decode'+str(i),1,text(14,i+42),270+i,False,True,0,
                                False,group=op) for i in range(12)),
                             *(reader(i) for i in range(10)))
        return
    if op=='pressure':
        # Run Algorithm 1 unmodified. Both P need real TTFT feedback before
        # any local branch can be eligible. No preloaded statistics.
        async def job(i,n,y,pause):
            await asyncio.sleep(pause)
            await r.one(f'load{i}',1,text(n,i),y,group=op)
        await asyncio.gather(*(job(i,311,2,.005*i) for i in range(5)))
        await asyncio.gather(*(job(10+i,32,38,.009*i) for i in range(4)),
                             *(job(20+i,1140,3,.36+.015*i) for i in range(6)),
                             *(job(30+i,7,3,.84+.022*i) for i in range(10)))
        return
    raise ValueError(op)
