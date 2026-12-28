"""Single-rank host staging check. Run on an idle card before starting services."""
import json
import statistics
import time

import torch


def bench(n, copies):
    size = 96*n*2048
    buf = bytearray(size)
    plain = torch.frombuffer(buf, dtype=torch.bfloat16).view(96, n, 1024)
    plain.view(torch.int16).random_()
    dev = torch.empty((96, ((n+127)//128)*128, 1024), dtype=torch.bfloat16, device="npu")
    pinned = torch.empty(plain.size(), dtype=plain.dtype, pin_memory=True)
    print("n",n,"pinned",pinned.is_pinned(),flush=True)
    stream = torch.npu.current_stream()
    out = []
    for mode in ("pageable","pinned","acl"):
        if mode == "acl":
            import acl
            handle = stream.npu_stream
        for up in (True,False):
            values = []
            host = plain if mode=="pageable" else pinned
            for i in range(copies+1):
                if not up:
                    plain.zero_()
                stream.synchronize()
                t = time.perf_counter()
                if mode != "pageable" and up:
                    pinned.copy_(plain)
                a = time.perf_counter()
                for k in range(96):
                    src,dst = host[k],dev[k,:n]
                    if not up:
                        src,dst=dst,src
                    if mode=="acl":
                        b = n*2048
                        assert acl.rt.memcpy_async(dst.data_ptr(), b, src.data_ptr(), b, 1 if up else 2, handle)==0
                    else:
                        dst.copy_(src,non_blocking=True)
                stream.synchronize()
                b = time.perf_counter()
                if mode != "pageable" and not up:
                    plain.copy_(pinned)
                z = time.perf_counter()
                if i>0:
                    values.append([1000*(b-a),1000*(z-t)])
                if up:
                    golden = plain.view(torch.int16).clone()
                else:
                    assert torch.equal(plain.view(torch.int16),golden)
            result = dict(tokens=n, mode=mode, direction="up" if up else "down",
                          samples=values, median=[statistics.median(v) for v in zip(*values)])
            print(mode,up,result["median"],flush=True)
            out.append(result)
    return out


if __name__ == "__main__":
    torch.npu.set_device(0)
    r = bench(127,6)+bench(1024,5)
    with open("copies.json","w") as f:
        json.dump(r,f)
