"""Start/stop only this run's single-rank vLLM servers and local RIDE manager."""
import json
import os
from pathlib import Path
import re
import secrets
import signal
import subprocess as sp
import sys
import time

from ride_ppd.common import CFG, IP, ROOT

os.chdir(ROOT)
LOG = ROOT/"logs"
LOG.mkdir(mode=0o700, exist_ok=True)
NAMES = list(CFG["slots"])
assert len(set(CFG["slots"].values())) == len(NAMES)


def boot(name):
    if name == "manager":
        return [sys.executable, "-m", "ride", "start", "--executor", "local",
                "--listen", f"{IP}:{CFG['manager']}", "--workspace", "ppd",
                "--state-file", str(ROOT/"management.json")], {}
    i = CFG["slots"][name]
    smi = sp.check_output(["npu-smi", "info", "-m"], text=True)
    ids = {int(logical): phys for phys, logical in re.findall(
        r"(?m)^\s*(\d+)\s+0\s+(\d+)\s+Ascend 910B2", smi)}
    assert f"No running processes found in NPU {ids[i]} " in sp.check_output(["npu-smi","info"],text=True)
    role = "kv_producer" if name.startswith("P") else "kv_consumer"
    transfer = dict(kv_connector="HostTCP", kv_connector_module_path="ride_ppd.connector",
                    kv_role=role, kv_load_failure_policy="fail")
    graph = dict(cudagraph_capture_sizes=[1, 2, 4, 8, 12, 16, 24, 32, 48, 64, 96, 128, 160, 192, 200, 208, 256, 512, 1024, 2048, 3072, 4096])
    args = ["vllm", "serve", CFG["model"], "--host", IP, "--port", str(CFG["api"][name]),
            "--served-model-name", CFG["served"], "--dtype", "bfloat16",
            "--tensor-parallel-size", "1", "--data-parallel-size", "1",
            "--max-model-len", str(CFG["seq_len"]), "--max-num-seqs", str(CFG["max_seqs"]),
            "--max-num-batched-tokens", str(CFG["batch_tokens"]),
            "--gpu-memory-utilization", str(CFG["memory"]),
            "--seed", str(CFG["seed"]), "--generation-config", "vllm",
            "--block-size", str(CFG["block_size"]), "--enable-prefix-caching",
            "--enable-chunked-prefill", "--no-enable-log-requests",
            "--additional-config", json.dumps(dict(enable_cpu_binding=False, recompute_scheduler_enable=False)),
            "--kv-transfer-config", json.dumps(transfer), "--compilation-config", json.dumps(graph)]
    return args, dict(ASCEND_RT_VISIBLE_DEVICES=str(i), PPD_INSTANCE=name)


def identity(pid):
    try:
        d = Path("/proc")/str(pid)
        return [str((d/"cwd").resolve(strict=True)), (d/"stat").read_text().rsplit(")", 1)[1].split()[19]]
    except OSError:
        return None


def service(name, op):
    assert name in [*NAMES, "manager"]
    path = LOG/f"{name}.pid"
    if path.exists():
        pid, birth = json.loads(path.read_text())
        if birth and identity(pid) == birth and birth[0] == str(ROOT) and os.getpgid(pid) == pid:
            if op == "stop":
                os.killpg(pid, signal.SIGTERM)
                print("stopping", name, pid)
            else:
                print("active", name, pid)
            return
    if op == "stop":
        return
    args, env = boot(name)
    (LOG/f"{name}.argv.json").write_text(json.dumps(args))
    with (LOG/f"{name}.log").open("ab") as out:
        out.write(f"\nSTART {time.time()}\n".encode())
        p = sp.Popen(args, env=dict(os.environ, **env), stdin=sp.DEVNULL,
                     stdout=out, stderr=out, start_new_session=True)
    path.write_text(json.dumps([p.pid, identity(p.pid)]))
    print("started", name, p.pid, flush=True)


if __name__ == "__main__":
    op = sys.argv[1]
    assert op in ("start", "stop")
    if op == "start":
        if not (ROOT/"rpc.key").exists():
            (ROOT/"rpc.key").write_bytes(secrets.token_bytes(32))
        (ROOT/"link.clock").touch(exist_ok=True)
    for name in sys.argv[2:] or NAMES:
        service(name, op)
