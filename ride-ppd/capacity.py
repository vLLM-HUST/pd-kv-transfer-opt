"""A conservative HBM reuse-distance check, with no fitted parameters.

For one request, consider the interval from its previous finish on the
instance until the controller posts the next prompt there. Salt separates
different sessions. While even one old block survives, all complete blocks
of other sessions released later must still exist: vLLM removes free pages
from the head, and returns hashed pages to the tail. Count each session's
pages only once, plus any final incomplete page pinned just before each
release. A second bound adds active streams at POST using the observed output
timestamps. One further page advance is reported separately as a model of
how the running-first scheduler acts before it admits a waiting request.
"""
from array import array
from bisect import bisect_left
from collections import Counter
import gzip
import sys

from ride_ppd.evidence import read
from ride_ppd.common import CFG


def token_stamps(folder):
    rows,_,_=read(folder)
    stamps={}
    with gzip.open(folder/"times.u64.gz","rb") as stream:
        for r in rows:
            ts=array("Q",stream.read(8*r["out"]))
            if sys.byteorder=="big":
                ts.byteswap()
            assert len(ts)==r["out"] and ts[0]==r["first"] and ts[-1]==r["last"]
            stamps[r["id"]]=ts
        assert not stream.read(1)
    return stamps


def at_post(req, t, owners, stamps, page):
    seen, scheduled = sum(owners.values()),sum(owners.values())
    active=0
    for r in req:
        if not r["first"]<t<r["D_finished"]:
            continue
        active+=1
        k=bisect_left(stamps[r["id"]],t)
        # k published tokens certify n+k-1 computed KV positions.
        n=r["n"]+k-1
        prior=owners.get(r["session"],0)
        seen+=(n+page-1)//page-prior
        # Scheduler model only. One more decoding step before the next
        # waiting request gets its cache lookup, if generation continues.
        scheduled+=(n+(k<r["out"])+page-1)//page-prior
    return seen,scheduled,active


def assess(p, facts, m, platform, folder=None):
    stamps=None
    result, misses = [],[]
    page=CFG["block_size"]
    for name,layout in sorted(platform["instances"].items()):
        side=name[0]
        # vLLM's BlockPool reserves one null block before allocating pages.
        available=layout["kv_tokens"]//page-1
        end=side+"_finished"
        req=sorted([x for x in facts if x["lane"]==int(name[1:]) and end in x],
                   key=lambda x:x[end])
        last={}
        released=[]
        counts=Counter()
        for x in req:
            i=x["session"]
            used=x["n"]+(x["out"]-1 if side=="D" else 0)
            blocks,tail=divmod(used,page)
            if i in last:
                pos,cacheable=last[i]
                start=x[side+"_post"]
                owners={}
                peak=newer=0
                for j in range(pos+1,len(released)):
                    t,other,k,partial=released[j]
                    if t>=start:
                        break
                    assert other!=i
                    # A later turn of the same other session can include
                    # earlier pages. Only its longest prefix counts.
                    prior=owners.get(other,0)
                    assert k>=prior
                    newer+=k-prior
                    owners[other]=k
                    peak=max(peak,newer+partial)
                lost=cacheable-x[side+"_apc"]//page
                assert lost*page==x[side+"_loss"]
                def floor(required):
                    return max(0,cacheable-max(0,available-required))
                basic=floor(peak)
                visible,scheduled,active=0,0,0
                if side=="D" and basic<lost and folder is not None:
                    if stamps is None:
                        stamps=token_stamps(folder)
                    visible,scheduled,active=at_post(req,start,owners,stamps,page)
                forced=max(basic,floor(visible))
                estimate=max(forced,floor(scheduled))
                counts.update(reuse=1,candidates=cacheable>0,possible=cacheable,lost=lost,
                              misses=lost>0,basic=basic,forced=forced,forced_reqs=forced>0,
                              after_running=abs(lost-estimate),
                              exact=lost==forced and lost>0,
                              residual=max(0,lost-forced),over=max(0,forced-lost))
                if lost or forced:
                    misses.append(dict(arm=m["arm"],instance=name,id=x["id"],turn=x["turn"],
                                       possible=cacheable,other_peak=peak,usable=available,
                                       actual_lost=lost,release_floor=basic,visible_at_post=visible or None,
                                       active_checked=active or None,capacity_floor=forced,
                                       residual=lost-forced,running_first_estimate=estimate,
                                       gap_ms=(start-released[pos][0])/1e6))
            else:
                assert x[side+"_apc"]==0
            last[i]=(len(released),blocks)
            released.append((x[end],i,blocks,int(tail!=0)))
        result.append(dict(arm=m["arm"],workload=m["workload"],qps=m["qps"],mode=m["mode"],
                           instance=name,available=available,sessions=len(last),requests=len(req),
                           **{k:counts[k] for k in ("reuse","candidates","possible","lost","misses",
                              "basic","forced","forced_reqs","exact","residual","over","after_running")}))
    for s in ("P","D"):
        assert sum(row["lost"] for row in result if row["instance"][0]==s)*page==sum(
            x.get(s+"_loss",0) for x in facts)
    return result,misses
