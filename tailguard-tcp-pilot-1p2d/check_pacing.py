"""Linux CPU-only loopback check of the real host_tcp sender, including flock."""
import json
import multiprocessing as mp
import socket
import statistics
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import host_tcp


def send(clock, endpoint, size, rate, gate):
    host_tcp.CLOCK = Path(clock)
    block = memoryview(b"x" * size)
    with socket.create_connection(endpoint, timeout=20) as sock:
        gate.wait(30)
        host_tcp.send_payload(sock, block, rate)


def receive(sock, size):
    with sock:
        sock.settimeout(20)
        buf = memoryview(bytearray(1024 * 1024))
        left = size
        while left:
            n = sock.recv_into(buf[:left])
            if not n or buf[0] != 120 or buf[n-1] != 120:
                raise IOError("truncated or mismatched stream")
            left -= n
        end = time.monotonic_ns()
        if sock.recv(1):
            raise IOError("extra payload")
        return end


def measure(flows, rate, total=192 * 1024**2):
    assert total % flows == 0
    ctx = mp.get_context("spawn")
    gate = ctx.Barrier(flows + 1)
    with tempfile.TemporaryDirectory() as tmp, socket.socket() as server:
        server.bind(("127.0.0.1", 0))
        server.listen(flows)
        server.settimeout(30)
        args = (str(Path(tmp) / "clock"), server.getsockname(), total // flows, rate, gate)
        workers = [ctx.Process(target=send, args=args) for _ in range(flows)]
        for p in workers:
            p.start()
        try:
            with ThreadPoolExecutor(flows) as pool:
                reads = [pool.submit(receive, server.accept()[0], total // flows)
                         for _ in workers]
                while gate.n_waiting < flows:
                    if any(p.exitcode is not None for p in workers):
                        raise RuntimeError("sender exited before barrier")
                    time.sleep(.001)
                start = time.monotonic_ns()
                gate.wait(30)
                stop = max(f.result() for f in reads)
            for p in workers:
                p.join(5)
                if p.exitcode != 0:
                    raise RuntimeError("sender failed")
            return total * 8 / (stop - start)
        finally:
            for p in workers:
                if p.is_alive():
                    p.terminate()
                p.join()


if __name__ == "__main__":
    for flows in (1, 4):
        for rate in (0, 1, 5, 10):
            values = [measure(flows, rate) for _ in range(3)]
            median = statistics.median(values)
            print(json.dumps(dict(flows=flows, target_gbps=rate, gbps=values,
                                  median=median, error_pct=(median / rate - 1) * 100
                                  if rate else None)), flush=True)
