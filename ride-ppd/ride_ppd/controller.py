"""Asynchronous RIDE application. One managed instance, disjoint experiment epochs."""
import argparse
import asyncio
from array import array
from hashlib import sha256
import json
import re
from urllib.parse import urlparse

from aiohttp import web, ClientSession, ClientTimeout, TCPConnector
from ride.sdk import PROTOCOL_VERSION, load_configuration

from .common import CFG, IP, endpoint, event, now, wire_size
from .policy import Policy, MissingCell
from .wire import handoff


def digest(tokens):
    return sha256(array("I", tokens)).hexdigest()


class App:
    def __init__(self, c):
        self.c = c
        self.transport=c.get("transport","full")
        if self.transport=="resident_suffix":
            assert "table" not in c and set(c["modes"])=={"probe","pd"}
        else:
            assert self.transport=="full"
        assert CFG == c["experiment"]
        self.policy = Policy(c)
        self.active = set()
        self.errors = 0
        self.routes = {}

    async def setup(self, app):
        # vLLM's HTTP server closes idle connections after 5 seconds.
        # Retire pooled sockets early. Never automatically retry inference.
        self.http = ClientSession(connector=TCPConnector(limit=0, keepalive_timeout=2.0),
                                  timeout=ClientTimeout(total=1800))

    async def close(self, app):
        await self.http.close()

    async def get(self, r):
        c, p = self.c, self.policy
        if r.path == "/identity":
            return web.json_response(dict(role=c["role"], id=c["id"], protocol_version=PROTOCOL_VERSION,
                                          configuration_sha256=c["_sha256"]))
        if r.path == "/health":
            return web.json_response({"status": "ok"})
        return web.json_response(dict(arm=p.arm, mode=p.mode, transport=self.transport, inflight=len(self.active),
                                      requests=sum(p.actions.values()), sessions=len(p.sessions),
                                      errors=self.errors, entries=len(p.engine.performance_data) if p.engine else 0,
                                      decisions={str(k): v for k, v in p.actions.items()}))

    async def begin(self, r):
        data = await r.json()
        mode, arm = data["mode"], data["arm"]
        if mode not in self.c["modes"] or not re.fullmatch(r"[A-Za-z0-9_-]{1,84}", arm):
            raise web.HTTPBadRequest()
        if self.active or self.errors:
            raise web.HTTPConflict()
        self.policy.start(arm, mode, data["origin"])
        event("begin", arm, mode=mode, origin=data["origin"], config=self.c["_sha256"], transport=self.transport)
        return await self.get(r)

    async def serve(self, r):
        received = now()
        obj = await r.json()
        x = obj.pop("ppd")
        rid = x["id"]
        if rid in self.active or x["arm"] != self.policy.arm or x["n"] != len(obj["prompt"]):
            raise web.HTTPConflict()
        self.active.add(rid)
        try:
            return await self.forward(r, x, obj, received)
        except Exception as exc:
            self.errors += 1
            if isinstance(exc, MissingCell):
                event("error", rid, reason="MissingCell", key=exc.key)
            else:
                event("error", rid, reason=type(exc).__name__)
            raise
        finally:
            self.active.remove(rid)

    async def forward(self, r, x, obj, received):
        rid, n, y = x["id"], x["n"], x["y"]
        start = now()
        act = self.policy.choose(x, start)
        decided = now()
        src = "P"+str(act["lane"])
        dst = "D"+str(act["lane"])
        assert obj["max_tokens"] == y and n + y <= CFG["seq_len"]
        assert obj["model"] == CFG["served"] and obj["stream"] and obj["return_token_ids"]
        audit = bool(self.policy.mode == "probe" and x.get("audit"))
        tag = dict(id=rid, n=n, proof=digest(obj["prompt"]), wire=not act["local"],
                   micro=x.get("micro", "") if self.policy.mode == "probe" else "", audit=audit)
        if self.transport=="resident_suffix" and not act["local"]:
            tag.update(resident_history=act["ctx"])
        obj["kv_transfer_params"] = {"ppd": tag}
        api = CFG["api"]
        event("route", rid, received=received, decision=start, decided=decided, **act)
        if not act["local"]:
            p = dict(obj, max_tokens=1, stream=False)
            p.pop("stream_options", None)
            async with self.http.post(endpoint(api[src])+"/v1/completions", json=p) as res:
                res.raise_for_status()
                reply = await res.json()
                assert reply["usage"]["prompt_tokens"] == n and reply["usage"]["completion_tokens"] == 1
            event("pdone", rid)
            ack = await handoff(dst, dict(tag, src=src, until=x["until"]))
            if ack.get("expired"):
                event("expired_rpc", rid)
                return web.json_response({"timeout": True}, status=504)
            assert ack["size"] == wire_size(tag)
        event("dto", rid)
        url = endpoint(api[dst])+"/v1/completions"
        async with self.http.post(url, json=obj) as res:
            res.raise_for_status()
            out = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
            await out.prepare(r)
            first = True
            async for part in res.content.iter_any():
                if first:
                    event("dfirst", rid)
                    first = False
                await out.write(part)
            event("dend", rid)
            await out.write_eof()
            return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--configuration")
    ap.add_argument("--configuration-sha256")
    a = ap.parse_args()
    c = load_configuration(a.configuration, a.configuration_sha256, role="ppd")
    url = urlparse(c["endpoint"])
    assert url.hostname == IP
    ctrl = App(c)
    app = web.Application()
    app.on_startup.append(ctrl.setup)
    app.on_cleanup.append(ctrl.close)
    for route in ("/health", "/identity", "/status"):
        app.router.add_get(route, ctrl.get)
    app.router.add_post("/begin", ctrl.begin)
    app.router.add_post("/v1/completions", ctrl.serve)
    web.run_app(app, host=IP, port=url.port, access_log=None)


if __name__ == "__main__":
    main()
