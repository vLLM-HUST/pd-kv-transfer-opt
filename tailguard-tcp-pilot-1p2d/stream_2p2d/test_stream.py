import importlib.util
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest


def module(name):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(name + ".py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


staging = module("staging")


def test_partial_payload_fails_closed():
    with pytest.raises(EOFError):
        staging.read_into(SimpleNamespace(recv_into=lambda _: 0), memoryview(bytearray(16)))


def test_read_into_fragments():
    def recv(view):
        view[:1] = b"a"
        return 1
    dest = bytearray(17)
    staging.read_into(SimpleNamespace(recv_into=recv), memoryview(dest))
    assert dest == b"a" * len(dest)


def test_install(tmp_path):
    module("install").install(tmp_path)
    text = (tmp_path / "host_tcp.py").read_text()
    compile(text, "host_tcp.py", "exec")
    assert "staging.read_into(sock, view)" in text and "hybrid state layout mismatch" in text


def test_mixed_dtype_layout_and_fences(monkeypatch):
    torch = pytest.importorskip("torch")
    operations = []
    stream = SimpleNamespace(wait_stream=lambda _: operations.append("wait"),
                             synchronize=lambda: operations.append("sync"))
    slot = SimpleNamespace(stream=stream)
    monkeypatch.setattr(torch, "npu", SimpleNamespace(current_stream=lambda: 0,
                                                     stream=lambda _: nullcontext()), raising=False)
    tensors = [torch.arange(32).reshape(4, 8).to(dtype).t()
               for dtype in [torch.bfloat16, torch.float16, torch.float32]]
    parts = list(zip(("attention", "conv", "recurrent"), tensors))
    buf = torch.zeros(sum(t.numel()*t.element_size() for t in tensors), dtype=torch.uint8)
    staging.transfer(slot, buf, parts, True, True)
    assert operations == ["wait", "sync"]
    assert bytes(buf.tolist()) == b"".join(t.contiguous().view(torch.uint8).numpy().tobytes() for t in tensors)
    received = [(k, torch.empty_like(t)) for k,t in parts]
    staging.transfer(slot, buf, received, False, True)
    assert all(torch.equal(t, v) for (_,t), (_,v) in zip(parts,received))
    assert operations[-1] == "sync" and len(operations) == 3
    with pytest.raises(ValueError, match="staging size"):
        staging.transfer(slot, buf, parts[:-1], False, False)
    assert operations[-1] == "sync" and len(operations) == 4
