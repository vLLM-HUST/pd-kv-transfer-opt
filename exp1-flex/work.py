"""Private paired input plans. Public receipt carries only sizes, timing and digests."""
import gzip
import hashlib
import json
from pathlib import Path
import random
from array import array

def sig(ids):
    return hashlib.sha256(array('I',ids)).hexdigest()

def generate(root, workload, count=100):
    p=Path(root)/"private"
    raw=gzip.decompress((p/"share.gz").read_bytes())
    m=json.loads((p/"share.manifest.json").read_bytes())
    assert m["trace_sha256"]==hashlib.sha256(raw).hexdigest()=="a846846cddb1acbeed60719dc7f30de0c45a2f1053ed655f178c41ad0b3080d9"
    data=json.loads(raw)[:count]
    contexts=gzip.decompress((p/"contexts.gz").read_bytes())
    assert hashlib.sha256(contexts).hexdigest()=="b72e230cd104b12319eeefef02d6a58ad6e1632c42167442a67338efa55add2c"
    ids=random.Random(42).sample(range(100),25)
    extra=dict(zip(ids,json.loads(contexts),strict=True))
    assert len({tuple(doc[k:k+128]) for _,_,_,doc in extra.values() for k in range(0,3072,128)})==600
    seen=set()
    t=0.
    rng=random.Random(42)
    seq=[]
    proof=[]
    for i,(key,turns) in enumerate(data):
        sid=key if key not in seen else f"{key}-{i}"
        seen.add(key)
        t+=rng.expovariate(1.)
        receipt=dict(session=i,lane=hash(sid)%2,arrival=round(t*1e9),turns=[])
        if workload=="W2" and i in extra:
            row,turn,start,part=extra[i]
            assert row not in m["selected_indices"] and len(part)==3072
            receipt.update(extension=sig(part))
            turns[0][0]=part+turns[0][0]
        assert sum(len(x)+y for x,y in turns)<=8192
        for k,(delta,y) in enumerate(turns,1):
            receipt["turns"].append(dict(add=len(delta),added=sig(delta),y=y,seed=42+i*1009+k))
        receipt["long"]=len(turns[0][0])>=512
        proof.append(receipt)
        seq.append((receipt["arrival"],sid,turns))
    if count==100:
        assert sum(len(t) for _,_,t in seq)==452
        assert sum(y for _,_,t in seq for _,y in t)==124713
        assert sum(len(t[0][0]) for _,_,t in seq)==12390+(76800 if workload=="W2" else 0)
    return seq,proof
