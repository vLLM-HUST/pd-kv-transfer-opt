import gzip
import json
from types import SimpleNamespace
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import hybrid
import intervals
import host_tcp


def test_intervals():
    plans = json.loads((HERE/"intervals.json").read_bytes())
    sessions = json.loads((HERE/"sessions.json").read_bytes())
    data = list(map(json.loads,gzip.open(HERE/"tokens.jsonl.gz")))
    assert len(plans)==32
    for s,p in zip(sessions,plans,strict=True):
        rows = [r for r in data if r["session"]==s["session"]]
        assert intervals.select(s,rows)==p
        assert all(r["target_tokens"] for r in rows[p["warmup"]:p["stop_exclusive"]])
        assert p["first"]==p["warmup"]+1 and p["decode"]==s["decode"]


def test_group_split():
    m = SimpleNamespace(remote_block_ids=[[21,22,23],[31],[41]],
                        local_full_block_ids=[[1,2,3],[0,0,4],[0,0,5]],
                        local_block_ids=[[2,3],[4],[5]])
    assert hybrid.split(m,[False,True,True],{(0,2)}) == ([[2],[0],[0]],[[3],[4],[5]])
    assert hybrid.split(m,[False,True,True],{(0,3),(1,4)}) == ([[1],[],[0]],[[2],[],[5]])


def test_clock(tmp_path,monkeypatch):
    if host_tcp.fcntl is None:
        monkeypatch.setattr(host_tcp,"fcntl",SimpleNamespace(flock=lambda *args:None,LOCK_EX=1,LOCK_UN=2))
    monkeypatch.setattr(host_tcp,"CLOCK",tmp_path/"clock")
    monkeypatch.setattr(host_tcp.time,"monotonic_ns",lambda: 1000)
    monkeypatch.setattr(host_tcp.time,"sleep",lambda _:None)
    sink = SimpleNamespace(sendall=lambda _:None)
    for _ in range(4):
        host_tcp.send_payload(sink,bytes(512),1)
    assert int.from_bytes(host_tcp.CLOCK.read_bytes(),"little")==1000+4*512*8


def test_absolute_pacing_and_bounded_recovery():
    size = host_tcp.CHUNK
    for rate in (1, 5, 10):
        tick = (8 * size + rate - 1) // rate
        due = host_tcp._deadline(0, 10**9, size, rate, first=True)
        assert due == 10**9 + tick
        for i in range(100):
            # A late wake-up must not add 100 us of drift on every send.
            due = host_tcp._deadline(due, due + 100_000, size, rate, first=False)
            assert due == 10**9 + (i + 2) * tick
        now = due + 10**9
        recovery = host_tcp._deadline(due, now, size, rate, first=False)
        assert recovery == now + tick - min(2_000_000, 8 * size // rate)
        assert host_tcp._deadline(due, now, size, rate, first=True) == now + tick
        # A competing sender must respect the reservations already made.
        assert host_tcp._deadline(now + 5000, now, 7, rate, first=False) == (
            now + 5000 + (56 + rate - 1) // rate)


def test_unlimited_keeps_payload_boundaries(tmp_path, monkeypatch):
    monkeypatch.setattr(host_tcp, "CLOCK", tmp_path / "clock")
    sent = []
    payload = b"x" * host_tcp.CHUNK + b"end"
    assert host_tcp.send_payload(SimpleNamespace(sendall=sent.append), payload, 0) == 0
    assert list(map(len, sent)) == [host_tcp.CHUNK, 3]
    assert b"".join(sent) == payload
    assert not host_tcp.CLOCK.exists()
