"""Decompose logical TCP payload, distinct from OS counters and HBM writes."""
from ride_ppd.common import BYTES, CFG
from ride_ppd.review import FIRST, REST
from demand import payload


def account(p,facts,m):
    first=history=prefix=evicted=tail=added=written=prior=0
    local=remote=avoided=0
    previous={}
    for x in facts:
        i=x["session"]
        if x["local"]:
            assert x["size"]==0 and x["D_ext"]==0
            local+=1
            avoided+=x["n"]
            continue
        remote+=1
        assert x["size"]==x["n"]*BYTES
        written+=x["D_ext"]
        if x["turn"]==1:
            first+=x["n"]
        else:
            # History includes the last generated output, which has not been
            # consumed. Count overlapping prompt positions, not byte identity.
            history+=x["hist"]
            prior+=previous[i]
            prefix+=x["D_apc"]
            evicted+=x["D_loss"]
            tail+=x["D_tail"]
            added+=x["add"]
            assert previous[i]<=x["hist"]
        previous[i]=x["n"]
    assert history==prefix+evicted+tail
    assert p["size"]==(first+history+added)*BYTES==(written+prefix+remote)*BYTES
    if "cell" in m:
        assert payload(m)==p["size"]
    return dict(arm=m["arm"],mode=m["mode"],workload=m["workload"],offered=m["qps"],
                requests=len(facts),sent=remote,local=local,bytes=p["size"],
                first_bytes=first*BYTES,remote_history_bytes=history*BYTES,
                remote_delta_bytes=added*BYTES,
                previous_P_prompt_positions_bytes=prior*BYTES,
                D_hit_bytes=prefix*BYTES,D_lost_block_bytes=evicted*BYTES,
                D_tail_bytes=tail*BYTES,logits_bytes=remote*BYTES,
                written_bytes=written*BYTES,local_full_payload_avoided=avoided*BYTES,
                unused_pct=100*(prefix+remote)*BYTES/p["size"])


def budget(cases,rows):
    def group(tag,sub):
        a=[r for r in sub if r["mode"]=="pd"]
        b=[r for r in sub if r["mode"]=="static"]
        first=sum(payload(r) for r in b)
        # Paired cases only. PD and Static have identical first prompts.
        assert len(a)==len(b) and {(x["cell"],x["sessions"]) for x in a}=={
            (x["cell"],x["sessions"]) for x in b}
        total=sum(payload(r) for r in sub)
        # Partition T2 by provenance, separately from the possible HBM hit.
        # Once the cache fills, the actual reusable fraction can be smaller.
        repeated=generated=added=reside=0
        page=CFG["block_size"]
        for r in a:
            h,w=r["workload"].split("_",1)
            n,y=FIRST[h]
            factor=BYTES*r["sessions"]
            repeated+=n*factor
            generated+=y*factor
            added+=REST[w][0]*factor
            reside+=((n+y-1)//page*page)*factor
        assert repeated==first and total==2*first+repeated+generated+added
        last=BYTES*3*sum(r["sessions"] for r in b)
        assert 0<=reside<=repeated+generated
        assert not a or last+reside<total
        measured=tag=="measured"
        def seen(field):
            if not measured:
                return None
            return sum(r[field] for r in rows if r["arm"].startswith("grid"))
        if measured:
            assert seen("previous_P_prompt_positions_bytes")==repeated
            assert seen("remote_history_bytes")==repeated+generated
            assert seen("remote_delta_bytes")==added
            assert seen("D_hit_bytes")+seen("D_lost_block_bytes")==reside
            assert seen("logits_bytes")==last
            assert seen("written_bytes")==total-seen("D_hit_bytes")-last
        return dict(group=tag,endpoints=len(sub),sessions_per_endpoint_type=sum(r["sessions"] for r in b),
                    pd_first=first,static_first=first,pd_followup=total-2*first,
                    bytes=total,minimum_link_hours=total*8/1e9/CFG["gbps"]/3600,
                    pd_t2_prior_prompt=repeated,pd_t2_generated=generated,pd_t2_added=added,
                    potential_D_hits=reside,measured_D_hits=seen("D_hit_bytes"),
                    measured_evicted=seen("D_lost_block_bytes"),last_tokens=last,
                    best_full_blocks_required=total-reside-last,measured_written=seen("written_bytes"))
    selected={r["arm"] for r in rows}
    measured=[r for j,r in enumerate(cases) if f"grid{j:03d}" in selected]
    actual=group("measured",measured)
    assert actual["bytes"]==sum(r["bytes"] for r in rows if r["arm"].startswith("grid"))
    return [group("original_plan",cases),group("first_34",cases[:34]),
            group("cancelled_queue_at_34",cases[34:]),actual]
