"""Run a bounded TCP-only calibration on the two allocated Coder workspaces."""

import json
import os
import secrets
import socket
import statistics
import subprocess
import sys
import time
from pathlib import Path


CHUNK = 256 * 1024
FLOWS = 4
ROUNDS = 128


def read(sock, n):
    buf = bytearray(n)
    view = memoryview(buf)
    while view:
        size = sock.recv_into(view)
        if not size:
            raise EOFError()
        view = view[size:]
    return buf


def configure(sock):
    sock.settimeout(8)
    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)


def server(peer):
    with socket.socket() as listener:
        listener.bind((socket.gethostbyname(socket.gethostname()), 0))
        listener.listen(FLOWS)
        listener.settimeout(75)
        nonce = secrets.token_hex(16)
        print(json.dumps([*listener.getsockname(), nonce]), flush=True)
        sockets = []
        deadline = time.monotonic()+75
        while len(sockets) < FLOWS:
            listener.settimeout(max(.01, deadline-time.monotonic()))
            sock, addr = listener.accept()
            if addr[0] != peer:
                sock.close()
                continue
            configure(sock)
            if read(sock, 32) != nonce.encode():
                raise ValueError("wrong probe")
            sockets.append(sock)
    ctl = sockets[0]
    block = bytes(CHUNK)
    for rate in (5, 1):
        for _ in range(22):
            delay = int.from_bytes(read(ctl, 4), "big")
            if delay > 10000:
                raise ValueError(delay)
            if delay:
                time.sleep(delay / 1e6)
            ctl.sendall(b"!")
        read(ctl, 1)
        start = time.monotonic()
        for i in range(ROUNDS * FLOWS):
            due = start + (i + 1) * CHUNK * 8 / (rate * 1e9)
            wait = due - time.monotonic()
            if wait > 0:
                time.sleep(wait)
            sockets[i % FLOWS].sendall(block)
    for sock in sockets:
        sock.close()


def client(host, port, nonce, expected):
    if socket.gethostbyname(socket.gethostname()) != expected or host == expected:
        raise ValueError("node mismatch")
    sockets = [socket.create_connection((host, int(port)), timeout=6, source_address=(socket.gethostbyname(socket.gethostname()), 0)) for _ in range(FLOWS)]
    for sock in sockets:
        configure(sock)
        sock.sendall(nonce.encode())
    ctl = sockets[0]

    def ping(delay):
        start = time.monotonic()
        ctl.sendall(delay.to_bytes(4, "big"))
        read(ctl, 1)
        return (time.monotonic() - start) * 1000

    rows = []
    for rate in (5, 1):
        base = [ping(0) for _ in range(11)]
        delay = max(0, round(10000 - 1000 * statistics.median(base)))
        adjusted = [ping(delay) for _ in range(11)]
        start = time.monotonic()
        ctl.sendall(b"+")
        for _ in range(ROUNDS):
            for sock in sockets:
                read(sock, CHUNK)
        elapsed = time.monotonic() - start
        size = FLOWS * ROUNDS * CHUNK
        rows.append(dict(target_gbps=rate, flows=FLOWS, payload_bytes=size,
                         elapsed_s=elapsed, payload_gbps=size * 8 / elapsed / 1e9,
                         raw_ms=base, added_us=delay, application_rtt_ms=adjusted))
    print(json.dumps(rows))


def remote(conf, node, *args):
    return ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=50", "-F", conf,
            os.environ[f"PD_SSH_{node}"], "python3", "-", *args]


def run(conf):
    source = Path(__file__).read_bytes()
    peer = subprocess.check_output(remote(conf, 112, "addr"), input=source, timeout=70).decode().strip()
    with subprocess.Popen(remote(conf, 180, "serve", peer), stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE) as p:
        p.stdin.write(source)
        p.stdin.close()
        host, port, nonce = json.loads(p.stdout.readline())
        result = subprocess.check_output(remote(conf, 112, "recv", host, str(port), nonce, peer),
                                         input=source, timeout=80)
        if p.wait(timeout=20):
            raise RuntimeError("sender failed")
    print(json.dumps(json.loads(result), indent=2))


if __name__ == "__main__":
    if sys.argv[1] == "addr":
        print(socket.gethostbyname(socket.gethostname()))
    elif sys.argv[1] == "serve":
        server(sys.argv[2])
    elif sys.argv[1] == "recv":
        client(*sys.argv[2:])
    else:
        run(sys.argv[1])
