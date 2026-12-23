"""Build the tested connector from its archived baseline without editing packages."""
import hashlib
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parents[1] / "results/2026-12-23-tailguard-tcp-2p2d/snapshot"


def build(source):
    assert hashlib.sha256(source).hexdigest() == "22d590a94fe77d03702e1e50b3116563bcb57498a2bb4b722c90d9901eb8ec65"
    s = source.decode().replace("import traceback", "import traceback\nimport staging")
    a = s.index("                data = bytearray")
    b = s.index("            except Exception:", a)
    s = s[:a] + '''                variant = staging.mode()
                size = sum(counts.values())
                rate = int((ROOT/"rate").read_text())
                def send(view, telemetry):
                    ready = time.time_ns()
                    time.sleep(float(os.environ["PILOT_DELAY_MS"])/1000)
                    sock.sendall(struct.pack("!QQQ",*counts.values()))
                    send_start = time.time_ns()
                    queued_ns = send_payload(sock,view,rate)
                    event("sent",rate=rate,request=rid,send_start=send_start,queued_ns=queued_ns,
                          rank=worker.tp_rank,d2h_start=start,d2h_end=ready,variant=variant,
                          **telemetry,**counts)
                if variant in ("original", "d_only"):
                    data = bytearray(size)
                    offset = 0
                    for _,t in parts:
                        raw = t.detach().cpu().contiguous().view(torch.uint8).numpy().reshape(-1)
                        data[offset:offset+raw.size] = memoryview(raw)
                        offset += raw.size
                    send(memoryview(data), dict(pieces=len(parts)))
                else:
                    with staging.acquire(size) as (slot, buf, view):
                        info = staging.transfer(slot,buf,parts,True,variant=="check")
                        send(view, info)
''' + s[b:]
    a = s.index("        first = time.time_ns()")
    return s[:a] + '''        first = time.time_ns()
        size = sum(counts.values())
        variant = staging.mode()
        if variant == "original":
            data = read(sock, size)
            received = time.time_ns()
            sock.close()
            offset = 0
            for _,tensor in expected:
                n = tensor.numel()*tensor.element_size()
                host_view = torch.frombuffer(data,dtype=tensor.dtype,count=tensor.numel(),offset=offset)
                tensor.copy_(host_view.view_as(tensor))
                offset += n
            submitted = time.time_ns()
            torch.npu.current_stream().synchronize()
            info = dict(copy_begin=received,submitted=submitted,synced=time.time_ns(),
                        pieces=len(expected),checked=False)
        else:
            with staging.acquire(size) as (slot, buf, view):
                recv_begin = time.time_ns()
                staging.read_into(sock, view)
                received = time.time_ns()
                sock.close()
                info = staging.transfer(slot,buf,expected,False,variant=="check")
                info["recv_begin"] = recv_begin
    event("received",request=meta["request_id"],rank=worker.tp_rank,
          start=start,first=first,received=received,variant=variant,**info,**counts)
'''


def install(target):
    target.mkdir(exist_ok=True, parents=True)
    # Preserve the exact Windows-generated artifact used on both NPU hosts.
    (target / "host_tcp.py").write_text(build((SOURCE / "host_tcp.py").read_bytes()),
                                         encoding="utf8", newline="\r\n")
    for p in [HERE / "staging.py", SOURCE / "hybrid.py", SOURCE / "replay.py"]:
        shutil.copyfile(p, target / p.name)


if __name__ == "__main__":
    import sys
    install(Path(sys.argv[1]))
