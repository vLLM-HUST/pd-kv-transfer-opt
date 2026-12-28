"""Per-phase RIDE identity and lifecycle receipt, never inline in the request path."""
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
import time

from ride.sdk import PeerClient, PROTOCOL_VERSION
from ride_ppd.common import CFG, ROOT, endpoint
from ride_ppd.policy import digest_table


def command(*args):
    proc = [sys.executable, "-m", "ride", *args, "--address", endpoint(CFG["manager"])]
    return json.loads(subprocess.check_output(proc, text=True, timeout=40))


def main():
    action, tag, *args = sys.argv[1:]
    name = "ppd-"+tag
    ep = endpoint(CFG["controller"])
    directory = ROOT/"phases"/tag
    client = PeerClient(ep, timeout=3)
    if action == "stop":
        assert client.get("/status")["inflight"] == 0
        assert client.get("/identity")["id"] == name
        print(command("stop", "controller", name))
        return
    if action == "status":
        print(command("describe", "controller", name))
        return
    assert action == "start"
    directory.mkdir(parents=True)
    cfg = dict(schema="ride.controller/v1", id=name, role="ppd", endpoint=ep,
               state_file=str(directory/"controller.db"), experiment=CFG,
               modes=["probe", "pd", "static"] if not args else ["pd", "static", "dynamic", "source"])
    if args==["--resident-suffix"]:
        # This diagnostic cannot construct a profile or run PPD.
        cfg.update(transport="resident_suffix",modes=["probe","pd"])
    elif args:
        path = str(Path(args[0]).resolve())
        cfg.update(table=path, table_sha256=digest_table(path))
        if args[1:]:
            assert args[1:]==["--checked-subset"]
            receipt=json.loads((Path(path)/"subset.json").read_bytes())
            assert receipt["table_sha256"]==cfg["table_sha256"]
            cfg.update(subset=receipt["keys"],modes=["pd","static","dynamic"])
    f = directory/"config.json"
    f.write_text(json.dumps(cfg, indent=2)+"\n")
    digest = sha256(f.read_bytes()).hexdigest()
    spec = directory/"instance.json"
    spec.write_text(json.dumps(dict(configuration=str(f), configuration_sha256=digest, endpoint=ep)))
    command("start", "controller", "ppd", "--name", name, "--config", str(spec))
    for _ in range(50):
        time.sleep(0.5)
        desc = command("describe", "controller", name)
        if desc.get("ready"):
            identity = client.get("/identity")
            assert identity == dict(id=name, role="ppd", protocol_version=PROTOCOL_VERSION, configuration_sha256=digest)
            receipt = dict(identity=identity, status=client.get("/status"), ready=desc["ready"],
                           executor="local", job=desc.get("job_id"), table=cfg.get("table_sha256"))
            if "transport" in cfg:
                receipt["transport"]=cfg["transport"]
            print(receipt)
            (directory/"ready.json").write_text(json.dumps(receipt, indent=2))
            return
        if desc.get("status") == "FAILED":
            break
    raise RuntimeError(str(desc)[:600])


if __name__ == "__main__":
    main()
