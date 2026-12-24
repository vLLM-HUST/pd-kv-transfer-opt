"""Install only into the pilot's independent package copy."""
from pathlib import Path
import hashlib
import sys


def change(path, pairs):
    source = path.read_text()
    for old,new in pairs:
        if source.count(old)!=1:
            raise ValueError((path,old,source.count(old)))
        source = source.replace(old,new)
    compile(source,str(path),"exec")
    path.write_text(source)


def install(packages):
    base = packages/"vllm_ascend/distributed/kv_transfer"
    connector = base/"kv_p2p/mooncake_connector.py"
    if hashlib.sha256(connector.read_bytes()).hexdigest() != "fe80f5bdccbdfa5d10956e11b4705a578df944bd9895bc9a914fc462adf5652a":
        raise RuntimeError("unrecognized native connector")
    change(connector,[
        ("            ptrs, lengths = self._get_registered_kv_tensor_buffers(kv_caches)",
         "            ptrs, lengths = [], []  # host TCP has no P2P device regions"),
        ("        global_te.register_buffer(register_regions.ptrs, register_regions.lengths)",
         "        if register_regions.ptrs: raise RuntimeError('expected TP2 hybrid TCP')"),
        ("            remote_block_ids=computed_block_ids,",
         "            remote_block_ids=computed_block_ids,\n            pilot_ticket=__import__('hybrid').grant(computed_block_ids),"),
        ("        # Clear the list once workers start the transfers",
         """            if not meta.requests[req_id].do_virtual and num_external_tokens:
                m = meta.requests[req_id]
                m.pilot_ticket = req.kv_transfer_params['pilot_ticket']
                m.pilot_hashes = list(req.block_hashes)
                m.pilot_boundary = len(req.prompt_token_ids)-1
        # Clear the list once workers start the transfers"""),

        ("    def get_finished(self) -> tuple[set[str], set[str]]:",
         "        __import__('hybrid').attach(self)\n\n    def get_finished(self) -> tuple[set[str], set[str]]:"),
        ("                    self.kv_recv_thread.add_request(",
         """                    if len(remote_transfer_ports) != 1:
                        raise RuntimeError("expected exactly one TP peer")
                    __import__('hybrid').enqueue(self, req_id, meta)
                    self.kv_recv_thread.add_request("""),
        ("                    self._transfer_kv_cache_all_groups(req_meta)",
         "                    __import__('hybrid').transfer(req_meta)"),
    ])
    change(base/"kv_pool/ascend_store/pool_worker.py",[
        ("        self.kv_caches = kv_caches",
         "        self.kv_caches = kv_caches\n        __import__('hybrid').register_pool(self)")])
    # D lookup is performed inside the native pull task. Do not schedule
    # another full-prefix restore via MultiConnector.
    change(base/"kv_pool/ascend_store/pool_scheduler.py",[
        ('        if self.kv_role == "kv_consumer" and not self.consumer_is_to_load:',
         '        if self.kv_role == "kv_consumer" and (not self.consumer_is_to_load or (request.kv_transfer_params or {}).get("do_remote_prefill")):')])


if __name__=="__main__":
    install(Path(sys.argv[1]))
