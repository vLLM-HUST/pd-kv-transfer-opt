"""Private Coder node launch for the Mooncake hybrid pilot."""
import json
import os
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).parent.resolve()


def spawn(name, argv, env):
    path = ROOT / (name + ".pid")
    if path.exists() and Path("/proc/" + path.read_text().strip()).exists():
        raise RuntimeError("already running " + name)
    with (ROOT / (name+".log")).open("ab") as out:
        p = subprocess.Popen(argv, env=env, start_new_session=True, stdin=subprocess.DEVNULL,
                             stdout=out, stderr=out)
    path.write_text(str(p.pid))
    print(name, p.pid)


def start(node, names, size=256):
    assert size in (128,256)
    producer = node == "180"
    role = "kv_producer" if producer else "kv_consumer"
    mapping = subprocess.check_output(["npu-smi","info","-m"],text=True)
    physical = [int(i) for i in re.findall(r"(?m)^\s*(\d+)\s+0\s+\d+\s+Ascend 910B2",mapping)]
    assert physical == ([1,5] if producer else [0,5,6,7])
    smi = subprocess.check_output(["npu-smi","info"], text=True)
    assert all(f"No running processes found in NPU {i} " in smi for i in physical)
    cg = Path("/sys/fs/cgroup/memory")
    left = int((cg/"memory.limit_in_bytes").read_text()) - int((cg/"memory.usage_in_bytes").read_text())
    if left < (size + 100 * len(names)) * 2**30:
        raise RuntimeError("insufficient cgroup headroom")
    ip = os.environ["VLLM_HOST_IP"]
    port = 44861 if producer else 45861
    segment = size * 2**30 // len(physical)
    store = dict(metadata_server="P2PHANDSHAKE", protocol="ascend", device_name="",
                 master_server_address=f"{ip}:{port}", global_segment_size=segment,
                 local_buffer_size=32*2**20, preferred_segment=True, prefer_alloc_in_same_node=True)
    (ROOT/"store.json").write_text(json.dumps(store))
    env = dict(os.environ, VLLM_API_KEY=(ROOT/"api.key").read_text().strip(), MOONCAKE_CONFIG_PATH=str(ROOT/"store.json"),
               MOONCAKE_MASTER=store["master_server_address"], MOONCAKE_GLOBAL_SEGMENT_SIZE=str(segment))
    if not (ROOT/"master.pid").exists() or not Path("/proc/"+(ROOT/"master.pid").read_text()).exists():
        spawn("master",["mooncake_master",f"--rpc_address={ip}",f"--rpc_port={port}",
                    f"--metrics_port={port+1}","--default_kv_lease_ttl=11000","--logtostderr=true"],env)
    for name in names:
        assert name in (["P0"] if producer else ["D0","D1"])
        idx = int(name[1])
        api = port + 10 + idx
        kv = port + 100 + idx*100
        tp = dict(dp_size=1,tp_size=2)
        pd = dict(kv_connector="MooncakeConnectorV1",kv_role=role,kv_buffer_device="npu",
                  kv_port=kv,kv_parallel_size=1,kv_rank=int(not producer),
                  kv_connector_extra_config=dict(prefill=tp,decode=tp))
        extra = dict(backend="mooncake",lookup_rpc_port=str(api),load_async=False)
        if not producer:
            extra.update(consumer_is_to_put=True,consumer_is_to_load=True,save_decode_cache=True)
        pool = dict(kv_connector="AscendStoreConnector",kv_role=role,kv_connector_extra_config=extra)
        transfer = dict(kv_connector="MultiConnector",kv_role=role,kv_load_failure_policy="fail",
                        kv_connector_extra_config=dict(connectors=[pd,pool]))
        graph = dict(cudagraph_capture_sizes=[1,2,4,8,16])
        if producer:
            graph["cudagraph_capture_sizes"].extend([1024,2048,3072,4096])
        else:
            graph.update(cudagraph_mode="FULL_DECODE_ONLY")
        argv = ["vllm","serve","/models/Qwen3.5-35B-A3B","--host",ip if producer else "127.0.0.1","--port",str(api),
                "--served-model-name","qwen35-35b-a3b","--dtype","bfloat16","--tensor-parallel-size","2",
                "--enable-expert-parallel","--data-parallel-size","1","--distributed-executor-backend","mp",
                "--max-model-len","262144","--max-num-seqs","16","--max-num-batched-tokens","4096",
                "--gpu-memory-utilization","0.8","--seed","216","--generation-config","vllm",
                "--block-size","128","--mamba-cache-mode","align","--enable-prefix-caching",
                "--additional-config",json.dumps(dict(enable_cpu_binding=False,recompute_scheduler_enable=not producer)),
                "--kv-transfer-config",json.dumps(transfer),"--compilation-config",json.dumps(graph)]
        (ROOT/(name+".json")).write_text(json.dumps(argv))
        spawn(name, argv, dict(env, ASCEND_RT_VISIBLE_DEVICES=f"{idx*2},{idx*2+1}",PILOT_INSTANCE=name))


if __name__ == "__main__":
    start(sys.argv[1],sys.argv[2:],int(os.environ.get("POOL_GIB","256")))
