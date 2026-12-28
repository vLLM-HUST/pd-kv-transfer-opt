"""Single-use Host TCP handoff, with one shared clock for both producers.

Only control frames traverse the controller. Worker memory is retained for a
single RPC, never used as a prefix cache. The data plane is loopback-only.
"""
import asyncio
import fcntl
import hashlib
import hmac
import json
import os
import socket
import socketserver
import struct
import threading
import time
import traceback

from .common import BYTES, CFG, IP, NAME, ROOT, event, now, wire_size

CHUNK = 256 * 1024
RATE = int(CFG["gbps"] * 1_000_000_000)
CLOCK = ROOT / "link.clock"
TIMEOUT = 1800


def frame(msg):
    raw = json.dumps(msg, separators=(",", ":")).encode()
    mac = hmac.digest((ROOT / "rpc.key").read_bytes(), raw, "sha256")
    return struct.pack("!I", len(raw)) + mac + raw


def verify(raw):
    if not hmac.compare_digest(raw[:32], hmac.digest((ROOT / "rpc.key").read_bytes(), raw[32:], "sha256")):
        raise ValueError("invalid frame")
    return json.loads(raw[32:])


def read(sock, size, data=None):
    if data is None:
        data = bytearray(size)
    view = memoryview(data)
    pos = 0
    while pos < size:
        n = sock.recv_into(view[pos:])
        if not n:
            raise EOFError((pos, size))
        pos += n
    return data


def receive(sock):
    size, = struct.unpack("!I", read(sock, 4))
    if not 0 < size <= 4096:
        raise ValueError(size)
    return verify(read(sock, 32 + size))


def transmit(sock, buf):
    # One global virtual finish time. Charge each chunk before the write.
    # A backlogged stream can recover at most 1 ms of scheduler jitter.
    assert RATE > 0
    first = last_due = credit = waits = 0
    with CLOCK.open("r+b", buffering=0) as f:
        for pos in range(0, len(buf), CHUNK):
            b = buf[pos:pos + CHUNK]
            fcntl.flock(f, fcntl.LOCK_EX)
            try:
                prev = int.from_bytes(os.pread(f.fileno(), 8, 0), "little")
                ns = now()
                start = max(prev, ns - (min(1_000_000, len(b)*8_000_000_000//RATE) if pos else 0))
                waits += max(0, start - ns)
                credit += max(0, ns - start)
                first = first or start
                last_due = start + (8_000_000_000 * len(b) + RATE - 1) // RATE
                os.pwrite(f.fileno(), last_due.to_bytes(8, "little"), 0)
            finally:
                fcntl.flock(f, fcntl.LOCK_UN)
            pause = last_due - now()
            if pause > 0:
                time.sleep(pause / 1e9)
            sock.sendall(b)
    return dict(first=first, due=last_due, waits=waits, credit=credit, rate=RATE)


class Server(socketserver.TCPServer):
    allow_reuse_address = True
    request_queue_size = 512


class Puller(socketserver.ThreadingMixIn, Server):
    daemon_threads = True


def listen(box, slots):
    # P serves one FIFO per worker. D can wait on multiple tickets while
    # unrelated requests continue to decode on the device.
    producer = NAME.startswith("P")

    class Handler(socketserver.BaseRequestHandler):
        def handle(self):
            s = self.request
            s.settimeout(TIMEOUT)
            rid = ""
            try:
                req = receive(s)
                rid = req["id"]
                size = wire_size(req)
                if not 0 < size <= BYTES * CFG["seq_len"]:
                    raise ValueError("invalid payload")
                if producer:
                    data, proof = box.pop(rid)
                    if len(data) != size or proof != req["proof"]:
                        raise ValueError("crossed handoff")
                    if now() > req["until"]:
                        event("expired", rid, size=size)
                        s.sendall(frame(dict(expired=True)))
                        return
                    digest = hashlib.sha256(data).hexdigest() if req["audit"] else None
                    s.sendall(frame(dict(size=size, digest=digest)))
                    t = now()
                    times = transmit(s, memoryview(data))
                    event("send", rid, size=size, begin=t, sha=digest, **times)
                else:
                    assert req["src"].startswith("P")
                    port = CFG["tcp"][req["src"]]
                    with socket.create_connection((IP, port), timeout=TIMEOUT) as p:
                        t = now()
                        p.sendall(frame(req))
                        head = receive(p)
                        if head.get("expired"):
                            s.sendall(frame(head))
                            return
                        assert head["size"] == size
                        begin = now()
                        slot = slots.get(timeout=TIMEOUT)
                        data = read(p, size, slot[:size].numpy())
                        end = now()
                    if req["audit"]:
                        assert head["digest"] == hashlib.sha256(data).hexdigest()
                    event("recv", rid, size=size, queued=t, begin=begin, end=end, sha=head["digest"])
                    if rid in box:
                        raise ValueError("duplicate ticket")
                    if end > req["until"]:
                        slots.put(slot)
                        s.sendall(frame(dict(expired=True)))
                    else:
                        box[rid] = (slot, req["proof"])
                        s.sendall(frame(dict(size=size)))
            except Exception as exc:
                event("wire_error", rid, reason=type(exc).__name__)
                traceback.print_exc()
                raise

    server = (Server if producer else Puller)((IP, CFG["tcp"][NAME]), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


async def handoff(dst, req):
    reader, writer = await asyncio.open_connection(IP, CFG["tcp"][dst])
    try:
        writer.write(frame(req))
        await writer.drain()
        n, = struct.unpack("!I", await reader.readexactly(4))
        if not 0 < n <= 4096:
            raise ValueError(n)
        return verify(await reader.readexactly(n + 32))
    finally:
        writer.close()
        await writer.wait_closed()
