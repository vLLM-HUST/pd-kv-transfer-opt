"""Secondary checks for the accepted run, separate from planning costs."""
from collections import Counter
from statistics import mean
from evidence import read, index, clocks
from replay import interpolate
from fit import error


def overlap(directory):
    rows,ev,meta=read(directory)
    ix=index(ev)
    sends=[x for x in ev if x['event']=='send' and x['src'].startswith('D')]
    exports=[x for x in ev if x['event']=='stage' and x['inst'].startswith('D')]
    batches=[x for x in ev if x['event']=='batch']
    if meta['op']=='overlap':
        # The CPU markers bracket a forward and the synchronized DMA.
        first=next(x for x in batches if x['inst']=='P0')
        done=ix[first['pf'][0]]['stage'][0]['dma_end']
        assert any(first['begin']<s['begin']<done for s in sends)
        print('first forward, outgoing DMA completed, history TX (ms)',round(first['ms'],3),
              round((done-first['begin'])/1e6,3),
              [(round((s['begin']-first['begin'])/1e6,3),round((s['ns']-first['begin'])/1e6,3))for s in sends])
    if meta['op']=='concurrent':
        assert len(sends)==len(exports)==10
        assert all(x['begin']<=x['locked']<=x['dma_end'] for x in exports)
        hits=[sum(b['inst']==s['src'] and bool(b['dec']) and s['begin']<=b['begin']<s['ns']for b in batches)
              for s in sends]
        print('decode batches submitted during each history TX',hits)
        assert sum(hits)>0


def natural(directory,ledger,model):
    rows,ev,m=read(directory)
    idx=index(ev)
    times=clocks(directory,rows)
    link=[]
    metrics=[]
    for x in ledger:
        rid=x['id']
        e=idx[rid]
        for s in e['send']:
            kind='history' if s['src'][0]=='D' else 'increment'
            stage,=[a for a in e['stage'] if a['inst']==s['src']]
            load,=[a for a in e['load'] if a['inst']==s['dst']]
            rx,=[a for a in e['recv'] if a['inst']==s['dst']]
            length=s['hi']-s['lo']
            if kind=='increment':
                copy=stage['copy_ms']+(stage['ns']-stage['dma_end'])/1e6
            else:copy=(stage['ns']-stage['locked'])/1e6
            # Actual service includes contention under the common rate limit.
            tx=(rx['end']-s['begin'])/1e6
            restore=(load['ns']-load['begin'])/1e6
            link.append(dict(id=rid,kind=kind,length=length,bytes=s['size'],copy_ms=copy,
                             tx_ms=tx,restore_ms=restore,shared_wait_ms=s['waits']/1e6,
                             guard_ms=(stage.get('locked',stage['begin'])-stage['begin'])/1e6,
                             pred_ms=interpolate(model[kind],length),actual_ms=copy+tx+restore))
    for group,items in [('all',ledger),('initial',[x for x in ledger if x['turn']==1]),
                        ('followup',[x for x in ledger if x['turn']>1]),
                        ('local',[x for x in ledger if x['owner']==x['worker']]),
                        ('remote',[x for x in ledger if x['owner']!=x['worker']])]:
        if not items:continue
        gaps=[(b-a)/1e6 for x in items for a,b in zip(times[x['id']],times[x['id']][1:])]
        metrics.append(dict(group=group,n=len(items),token_gaps=len(gaps),
            ttft_ms=mean(x['ttft_ms'] for x in items),itl_ms=mean(gaps) if gaps else '',
            e2e_ms=mean(x['e2e_ms']for x in items),ttft_le_350=sum(x['ttft_ms']<=350 for x in items),
            gaps_le_40=sum(g<=40 for g in gaps),mean_pre_ms=mean(x['actual_ms']for x in items),
            pre_mae_ms=error(items)['mae_ms'],pre_wape_pct=error(items)['wape_pct']))
    print('owners',Counter(x['owner']for x in ledger if x['turn']==1))
    print('placement',Counter((x['turn']==1,x['worker'][0])for x in ledger))
    print('KV service under load',error(link))
    return link,metrics
