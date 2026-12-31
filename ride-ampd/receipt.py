"""Create a publishable receipt without system identifiers or private paths."""
import hashlib
from importlib.metadata import version
import json
import platform
from pathlib import Path
import re

from ride_ppd.common import ROOT, CFG, BYTES

RIDE='babba3b4a2cc9c30eda9a55367a52940cd1dc023'
def fingerprint(p):
    return hashlib.sha256(Path(p).read_bytes().replace(b"\r\n",b"\n")).hexdigest()


def main(verify_restart=False):
    pkgs = ["vllm","vllm-ascend","torch","torch-npu","ride-control-plane",
            "aiohttp","tokenizers","numpy","transformers"]
    mdir = Path(CFG["model"])
    model = json.loads((mdir/"config.json").read_bytes())
    layout = {k:model[k] for k in ("architectures","hidden_size","num_hidden_layers",
                                    "num_attention_heads","num_key_value_heads","torch_dtype")}
    bytes_per = 2*2*layout["num_hidden_layers"]*layout["num_key_value_heads"]*(
        layout["hidden_size"]//layout["num_attention_heads"])
    assert bytes_per == BYTES and layout["torch_dtype"]=="bfloat16"
    physical = {}
    for inst in CFG["slots"]:
        log = ROOT/"logs"/inst
        args=json.loads(log.with_suffix(".argv.json").read_bytes())
        check = {"--tensor-parallel-size":"1", "--data-parallel-size":"1",
                 "--dtype":"bfloat16","--block-size":str(CFG["block_size"]),
                 "--max-num-seqs":str(CFG["max_seqs"]),"--max-model-len":str(CFG["seq_len"]),
                 "--max-num-batched-tokens":str(CFG["batch_tokens"]),
                 "--gpu-memory-utilization":str(CFG["memory"])}
        assert all(args[args.index(k)+1]==v for k,v in check.items())
        assert args[args.index('--scheduler-cls')+1]=='ride_ppd.scheduler.Priority' and '--async-scheduling' in args
        assert "--enable-prefix-caching" in args and "--enable-chunked-prefill" in args
        tc=json.loads(args[args.index("--kv-transfer-config")+1])
        assert tc["kv_connector"] == "HostTCP"
        assert tc["kv_role"] == ("kv_producer" if inst.startswith("P") else "kv_consumer")
        text=log.with_suffix(".log").read_text(errors="ignore").rsplit("\nSTART ",1)[-1]
        sizes=re.findall(r"KV cache size: ([\d,]+) tokens",text)
        physical[inst]=dict(kv_tokens=int(sizes[-1].replace(",","")), flags=check,
                            scheduler='ride_ppd.scheduler.Priority',async_scheduling=True,
                            transfer=tc, prefix_caching=True, chunked_prefill=True,
                            graph_request=json.loads(args[args.index("--compilation-config")+1]))
    receipt=dict(python=platform.python_version(),packages={p:version(p) for p in pkgs},
                 model=layout, model_hashes={s:fingerprint(mdir/s) for s in (
                     "config.json","tokenizer.json","model.safetensors.index.json")},
                 instances=physical,bytes_per_token=bytes_per, ride_commit=RIDE,
                 experiment_sha256=fingerprint(ROOT/"experiment.json"))
    for inst in CFG["slots"]:
        layouts=[]
        for p in (ROOT/"logs").glob(inst+"-*.jsonl"):
            with p.open() as f:
                line=f.readline()
            if not line:continue
            a=json.loads(line)
            if a["event"]=="layout":layouts.append(a)
        x=max(layouts,key=lambda r:r["ns"])
        assert x["layers"]==48 and x["shape"][1:]==[128,8,128]
        assert x["shape"][0]*128==physical[inst]["kv_tokens"]
        physical[inst]["layout"]={k:x[k] for k in ["layers","dtype","shape","strides"]}
    receipt["source"]={p.relative_to(ROOT).as_posix():fingerprint(p) for p in sorted((ROOT/"ride_ppd").glob("*.py"))}
    baseline=ROOT/"platform.json"
    if verify_restart:
        assert receipt==json.loads(baseline.read_bytes()), "Hardware/runtime changed on restart"
        baseline=ROOT/"resident-platform.json"
    baseline.write_text(json.dumps(receipt,indent=2)+"\n")
    print({key:r["kv_tokens"] for key,r in physical.items()},receipt["packages"])


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("--verify-restart",action="store_true")
    main(parser.parse_args().verify_restart)
