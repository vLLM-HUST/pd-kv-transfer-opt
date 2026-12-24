"""Bounded, rank-local staging for the TP2 host TCP connector."""
import os
import queue
import time
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(os.environ.get("ROOT", "."))
pool = queue.LifoQueue()
for _ in range(2):
    pool.put(None)


def mode():
    value = (ROOT / "mode").read_text().strip()
    if value not in ("original", "stream", "check", "d_only"):
        raise ValueError(value)
    return value


class Slot:
    def __init__(self, torch):
        self.stream = torch.npu.Stream()
        self.host = None

    def reserve(self, torch, size):
        if self.host is None or self.host.numel() < size:
            # Only grow while idle. Limit retained slack to one 8 MiB quantum.
            q = 8 << 20
            self.host = torch.empty(max(q, (size + q - 1) // q * q),
                                    dtype=torch.uint8, device="cpu", pin_memory=True)
            if not self.host.is_pinned():
                raise RuntimeError("page-locked allocation required")
        return self.host[:size]


@contextmanager
def acquire(size):
    import torch
    slot = pool.get(timeout=420)
    try:
        if slot is None:
            slot = Slot(torch)
        buf = slot.reserve(torch, size)
        yield slot, buf, memoryview(buf.numpy())
    finally:
        pool.put(slot if size <= 256 << 20 else None)


def read_into(sock, view):
    while view:
        n = sock.recv_into(view)
        if not n:
            raise EOFError("incomplete KV")
        view = view[n:]


def layout(parts, buf):
    pos = 0
    for _, t in parts:
        n = t.numel() * t.element_size()
        yield t, buf[pos:pos+n].view(t.dtype).view_as(t)
        pos += n
    if pos != buf.numel():
        raise ValueError("incorrect staging size")


def transfer(slot, buf, parts, sending, verify):
    import torch
    begin = time.time_ns()
    with torch.no_grad():
        if sending:
            # Preserve ordering with prefill before reading any granted blocks.
            slot.stream.wait_stream(torch.npu.current_stream())
        with torch.npu.stream(slot.stream):
            try:
                for t, host in layout(parts, buf):
                    dst, src = (host, t) if sending else (t, host)
                    dst.copy_(src, non_blocking=True)
                submitted = time.time_ns()
            finally:
                # No hand-off, remote release or slot reuse before DMA finishes.
                slot.stream.synchronize()
        finished = time.time_ns()
        if verify:
            for t, host in layout(parts, buf):
                observed = t.detach().cpu().contiguous().view(torch.uint8)
                if not torch.equal(observed, host.view(torch.uint8)):
                    raise RuntimeError("device readback differs from TCP staging")
    return dict(copy_begin=begin, submitted=submitted, synced=finished,
                pieces=len(parts), checked=verify)
