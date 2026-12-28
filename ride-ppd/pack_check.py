"""Test transfer layout and host memory on the target NPU."""
import json
import statistics
import time
import torch


def check(n):
    size = 96*n*2048
    buf = bytearray(size)
    plain = torch.frombuffer(buf, dtype=torch.bfloat16).view(96,n,1024)
    plain.view(torch.int16).random_()
    dev = torch.empty((96, ((n+127)//128)*128, 1024), dtype=torch.bfloat16, device="npu")
    staging = torch.empty_like(plain, device="npu")
    stream = torch.npu.current_stream()
    pinned = torch.empty_like(plain, pin_memory=True)
    out = []
    for mode in ("plain","packed","pinned","packed_pinned"):
        host = pinned if "pinned" in mode else plain
        host.copy_(plain)
        for up in [True, False]:
            sam = []
            for rep in range(7):
                if not up:
                    host.zero_()
                pieces = [(host[k],dev[k,:n]) for k in range(96)]
                packed = mode.startswith("packed")
                if packed:
                    pieces = [(host,staging)] + [(staging[k],dev[k,:n]) for k in range(96)]
                stream.synchronize()
                t = time.perf_counter()
                for h,d in pieces if up else reversed(pieces):
                    a,b = (h,d) if up else (d,h)
                    b.copy_(a,non_blocking=True)
                enq = time.perf_counter()
                stream.synchronize()
                end = time.perf_counter()
                if up:
                    golden = host.view(torch.int16).clone()
                else:
                    assert torch.equal(host.view(torch.int16),golden)
                if rep>0:
                    sam.append([(enq-t)*1000,(end-t)*1000])
            res=dict(n=n, mode=mode, up=up, ms=sam,med=[round(statistics.median(v),3) for v in zip(*sam)])
            out.append(res)
            print(n, mode, up, *res["med"], flush=True)
    return out


if __name__ == "__main__":
    torch.npu.set_device(0)
    tests = []
    for n in (128,127,1024):
        tests.extend(check(n))
    with open("packing.json","w") as f:
        json.dump(tests,f)
