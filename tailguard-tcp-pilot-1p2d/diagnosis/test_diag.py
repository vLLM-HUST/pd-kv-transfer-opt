"""CPU checks for physical block accounting and whole-queue head blocking."""
import sys
from pathlib import Path
from types import SimpleNamespace as N

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
sys.path.insert(0,str(HERE.parent))
import block_diag as d


def test_shared_and_evictable(monkeypatch):
    blocks=[N(ref_cnt=ref,block_hash=h,is_null=i==0,block_id=i)
            for i,(ref,h) in enumerate([(0,None),(0,"a"),(1,"b"),(2,"c"),(0,None)])]
    pool=N(blocks=blocks,get_num_free_blocks=lambda:2)
    monkeypatch.setattr(d,"held",{"r":[2,3],"q":[3]})
    assert d.snapshot(N(block_pool=pool))==dict(free=2,evictable=1,pinned=2,exclusive=1,owners=2)


def test_reject_includes_watermark(monkeypatch):
    got=[]
    monkeypatch.setattr(d,"event",lambda kind,**fields:got.append((kind,fields)))
    monkeypatch.setattr(d,"held",{})
    m=N(block_pool=N(blocks=[],get_num_free_blocks=lambda:3))
    d.enter()
    d.fail(m,N(request_id="head"),"full",4,1,0)
    d.reason="allocation"
    d.leave(N(waiting=[1,2,3],skipped_waiting=[],running=[],kv_cache_manager=m),4096,{},[])
    assert got[0][1]["denial"]==["head","full",4,3,1,0]
    assert got[0][1]["waiting_n"]==3 and got[0][1]["work"]==0
