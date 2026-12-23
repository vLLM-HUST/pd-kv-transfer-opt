"""Causal placement controls beyond upstream PPD, all on the same session plan.

Only the present input, last completed turn, current submissions and token
notifications are observed. Neither target length nor future turns are used.
"""
from collections import Counter,defaultdict
import math

PAGE=2048
STATE=64_389_120
ATTN=41_943_040


def aligned(n):
    return n//PAGE*PAGE


def landing(n):
    """Last completed checkpoint before first sampling, if it saves a partial page."""
    b=aligned(n-1)
    return b if 0<b<n-1 else None


def repair_at(n,ctx):
    """On the first follow-up, only when all of the final complete pages
    are in the observed prefix. A new 4096-position step should be at stake.
    No history is requested based on a future turn or its generated text.
    """
    b=landing(n)
    return b if b and ctx>=b>=2*PAGE else None


def bytes_if_pd(n,ctx):
    # Two ranks together. Assume previous complete attention pages recoverable.
    return STATE + ATTN*max(0,math.ceil((n-1)/PAGE)-min(n-1,ctx)//PAGE)


class Live:
    """Requests remain charged to the network until the first streamed token."""
    methods={'spill','append','anchor','heavy','open','local','coin','queue','budget','stall',
             'boundary','all_d','long_cut','long_pd','repair','late_pd','long_repair','borrow'}
    def __init__(self,mode,seed=0):
        self.mode=mode
        self.seed=seed
        self.inflight=Counter()
        self.decoding=Counter()
        self.to_first=Counter()
        self.backlog=Counter()
        self.wire=Counter()
        self.warm={}
        self.issued={}
        self.started=set()
        self.by_lane=defaultdict(int)

    def decide(self,r,d,k):
        lane=r['lane']
        i=lane,k
        assert i not in self.issued and self.by_lane[lane]==k
        n,ctx=r['input'],r['context']
        old=self.warm.get(lane,0)
        depth=min(old,aligned(min(n-1,ctx)))
        suffix=n-depth
        b=bytes_if_pd(n,ctx)
        occupied=self.to_first[d]
        victims=self.decoding[d]
        other=sum(self.wire.values())
        local=k>0
        reason='first' if not k else 'keep'
        long_only=self.mode in ('long_cut','long_pd','long_repair')
        if not k and (self.mode=='all_d' or (long_only and n-1<2*PAGE)):
            local,reason=True,'first_on_D'
        cut=landing(n) if not k and not local and self.mode in ('boundary','long_cut') else None
        if cut:
            b-=ATTN
            reason='first_cut'
        if k:
            if self.mode=='spill':
                # One transfer per D at a time, offered to multi-page work.
                if not occupied and suffix>PAGE:
                    local,reason=False,'page'
            elif self.mode=='append':
                if not occupied and r['append']>PAGE:
                    local,reason=False,'append'
            elif self.mode=='anchor':
                # Defer moving a large remote prefix into D computation.
                if suffix>n/2 and suffix>=4*4096 and b<=STATE+ATTN:
                    local,reason=False,'keep_P'
            elif self.mode=='heavy':
                if suffix>4096:
                    local,reason=False,'large'
            elif self.mode=='open':
                if not occupied:local,reason=False,'open'
            elif self.mode=='queue':
                if not occupied and victims:
                    local,reason=False,'busy'
            elif self.mode=='budget':
                # D service before first token vs aggregate wire serialization.
                if not occupied and (self.backlog[d]+math.ceil(suffix/PAGE))*.39>=(other+b)/125e6:
                    local,reason=False,'budget'
            elif self.mode=='stall':
                # Value of avoiding one local service step for existing streams.
                if (not occupied and victims and
                    (victims+1)*math.ceil(suffix/PAGE)*.39 >= (other+b)/125e6):
                    local,reason=False,'stall'
            elif self.mode=='coin':
                import hashlib
                u=int(hashlib.sha256(f'{self.seed}:{lane}:{k}'.encode()).hexdigest()[:8],16)
                if u < 2**30: local,reason=False,'coin'
            elif self.mode in ('repair','late_pd','long_repair','borrow'):
                if k==1 and (target:=repair_at(n,ctx)):
                    local=False
                    if self.mode=='late_pd':
                        reason='late_full'
                    else:
                        reason='borrow' if self.mode=='borrow' else 'repair'
                        cut=target
                        b=STATE
            elif self.mode not in {'local','boundary','all_d','long_cut','long_pd'}:
                raise ValueError(self.mode)
        steps=math.ceil(suffix/PAGE) if local else int(bool(cut))
        obs=dict(prior_local=old,depth=depth,suffix=suffix,est_bytes=b,occupied=occupied,
                 victims=victims,local_steps=self.backlog[d],wire=other,ongoing=self.inflight[d])
        self.issued[i]=(d,local,b,steps,n,cut or depth)
        self.inflight[d]+=1
        self.to_first[d]+=int(not local)
        self.backlog[d]+=steps
        if not local:self.wire[d]+=b
        return dict(local=local,why=reason,seen=obs,**({'cut':cut} if cut else {}))

    def first(self,j,k):
        i=j,k
        assert i not in self.started
        d,local,b,steps,n,_=self.issued[i]
        self.started.add(i)
        self.decoding[d]+=1
        self.to_first[d]-=int(not local)
        self.backlog[d]-=steps
        if not local:self.wire[d]-=b
        assert min(self.to_first[d],self.wire[d],self.backlog[d])>=0

    def finish(self,j,k):
        i=j,k
        assert i in self.started
        d,local,b,steps,n,depth=self.issued[i]
        self.inflight[d]-=1
        self.decoding[d]-=1
        self.by_lane[j]+=1
        self.warm[j]=aligned(n-1) if local else depth
        assert min(self.inflight[d],self.decoding[d])>=0
