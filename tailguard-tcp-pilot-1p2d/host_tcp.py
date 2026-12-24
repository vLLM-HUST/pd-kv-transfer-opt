"""Host staging for the native TP2 Hybrid pull. No device pointers on the wire."""
if __import__("sys").platform != "win32":
    import fcntl
else:
    fcntl = None
import json
import os
from pathlib import Path
import secrets
import socket
import struct
import threading
import time
import traceback

from tcp_probe import read, CHUNK

ROOT = Path(os.environ.get("ROOT", "."))
CLOCK = ROOT / "aggregate.clock"
MAX_CATCHUP_NS = 2_000_000


def event(kind, **fields):
    row = dict(event=kind, ts_ns=time.time_ns(), instance=os.getenv("PILOT_INSTANCE"), **fields)
    with (ROOT / f"events-{os.getpid()}.jsonl").open("a") as out:
        out.write(json.dumps(row, separators=(",",":"))+"\n")


def _deadline(last, now, size, rate, first):
    # Pay for the first chunk after idle in full. While a stream is backlogged,
    # absorb scheduling jitter, but never bank more than one chunk or 2 ms.
    credit = 0 if first else min(MAX_CATCHUP_NS, 8 * CHUNK // rate)
    return max(last, now - credit) + (8 * size + rate - 1) // rate


def send_payload(sock, data, rate):
    """Pace aggregate payload in Gbit/s. Zero explicitly bypasses all pacing."""
    if rate == 0:
        for pos in range(0, len(data), CHUNK):
            sock.sendall(data[pos:pos + CHUNK])
        return 0
    if rate not in (1, 5, 10):
        raise ValueError(rate)
    queued_ns = 0
    # Each sender needs a distinct open file description for flock. Never use
    # O_APPEND: update the fixed slot in place without truncating on every write.
    CLOCK.touch(exist_ok=True)
    with CLOCK.open("r+b") as clock:
        for pos in range(0,len(data),CHUNK):
            chunk = data[pos:pos+CHUNK]
            fcntl.flock(clock,fcntl.LOCK_EX)
            try:
                clock.seek(0)
                last = int.from_bytes(clock.read(8),"little")
                now = time.monotonic_ns()
                queued_ns += max(0,last-now)
                due = _deadline(last, now, len(chunk), rate, first=(pos == 0))
                clock.seek(0)
                clock.write(due.to_bytes(8,"little"))
                clock.flush()
            finally:
                fcntl.flock(clock,fcntl.LOCK_UN)
            delay = (due-time.monotonic_ns())/1e9
            if delay > 0:
                time.sleep(delay)
            sock.sendall(chunk)
    return queued_ns


def views(worker, groups):
    for g, ids in enumerate(groups):
        spec = worker.kv_cache_config.kv_cache_groups[g]
        state = worker._is_mamba_group[g]
        for layer in sorted(spec.layer_names):
            tensors = worker.kv_caches[layer]
            if not isinstance(tensors,(tuple,list)):
                tensors = [tensors]
            if state and len(tensors) != 2:
                raise ValueError("expected conv and recurrent tensors")
            for k, tensor in enumerate(tensors):
                scale,rem = divmod(tensor.shape[0],worker.num_blocks)
                if rem or not scale:
                    raise ValueError("invalid block scale")
                for bid in ids:
                    if not 0 < bid < worker.num_blocks:
                        raise ValueError("null/out-of-range block")
                    view = tensor[bid*scale:(bid+1)*scale]
                    yield (("conv","recurrent")[k] if state else "attention"), view


def sizes(parts):
    result = dict(attention=0,conv=0,recurrent=0)
    for kind,tensor in parts:
        result[kind] += tensor.numel()*tensor.element_size()
    return result


def grant(blocks):
    ticket = secrets.token_hex(32)
    for rank in range(2):
        with (ROOT/f"grant-{ticket}-{rank}").open("x") as out:
            json.dump([time.monotonic(),blocks],out)
    return ticket


def serve(worker):
    import torch
    dev = torch.npu.current_device()
    listener = socket.socket()
    listener.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1)
    listener.bind((os.environ["VLLM_HOST_IP"],worker.handshake_port+500))
    listener.listen(16)

    def handle(sock):
        with sock:
            try:
                torch.npu.set_device(dev)
                sock.settimeout(420)
                ticket = read(sock,32).hex()
                path = ROOT/f"grant-{ticket}-{worker.tp_rank}"
                with path.open() as f:
                    path.unlink()
                    created,blocks = json.load(f)
                if time.monotonic()-created > 420:
                    raise ValueError("expired request")
                length = int.from_bytes(read(sock,4),"big")
                if length > 65536:
                    raise ValueError("oversize plan")
                indices = json.loads(read(sock,length))
                if any(p != sorted(set(p)) or any(i < 0 for i in p) for p in indices):
                    raise ValueError("invalid requested block positions")
                selected = [[ids[j] for j in positions]
                            for ids,positions in zip(blocks,indices,strict=True)]
                parts = list(views(worker,selected))
                counts = sizes(parts)
                start = time.time_ns()
                data = bytearray(sum(counts.values()))
                offset = 0
                for _,t in parts:
                    raw = t.detach().cpu().contiguous().view(torch.uint8).numpy().reshape(-1)
                    data[offset:offset+raw.size] = memoryview(raw)
                    offset += raw.size
                ready = time.time_ns()
                time.sleep(float(os.environ["PILOT_DELAY_MS"])/1000)
                sock.sendall(struct.pack("!QQQ",*counts.values()))
                send_start = time.time_ns()
                rate = int(os.environ["PILOT_GBPS"])
                queued_ns = send_payload(sock,memoryview(data),rate)
                event("sent",send_start=send_start,rate=rate,queued_ns=queued_ns,rank=worker.tp_rank,d2h_start=start,d2h_end=ready,**counts)
            except Exception:
                traceback.print_exc()

    def accept():
        while True:
            sock,peer = listener.accept()
            if peer[0] != os.environ["PILOT_D_HOST"]:
                sock.close()
                continue
            threading.Thread(target=handle,args=(sock,),daemon=True).start()
    threading.Thread(target=accept,daemon=True).start()


def pull(worker, meta, ticket, indices, local):
    import torch
    expected = list(views(worker,local))
    counts = sizes(expected)
    start = time.time_ns()
    host = meta["remote_host"]
    if host != os.environ["PILOT_P_HOST"]:
        raise RuntimeError("unexpected producer")
    port = meta["remote_handshake_port"]+500
    with socket.create_connection((host,port),timeout=420,
                                  source_address=(os.environ["VLLM_HOST_IP"],0)) as sock:
        plan = json.dumps(indices).encode()
        sock.sendall(bytes.fromhex(ticket)+len(plan).to_bytes(4,"big")+plan)
        if struct.unpack("!QQQ",read(sock,24)) != tuple(counts.values()):
            raise ValueError("hybrid state layout mismatch")
        first = time.time_ns()
        data = read(sock,sum(counts.values()))
        received = time.time_ns()
    offset = 0
    for _,tensor in expected:
        size = tensor.numel()*tensor.element_size()
        host_view = torch.frombuffer(data,dtype=tensor.dtype,count=tensor.numel(),offset=offset)
        tensor.copy_(host_view.view_as(tensor))
        offset += size
    torch.npu.current_stream().synchronize()
    event("received",request=meta["request_id"],rank=worker.tp_rank,
          start=start,first=first,received=received,**counts)
