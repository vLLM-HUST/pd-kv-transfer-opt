"""Fast CPU tests, including failure injections on copies of real logs.

Run with the pinned PPD checkout on PYTHONPATH to also check the online policy.
Temporary artificial endpoint scores are used for branch coverage only.
"""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

from bounds import endpoint
from ride_ppd.evidence import audit, read, union
from ride_ppd.review import FIRST, REST, RATES, matched, measure, discretize
from validate import probe
from reproduce import BASE, check_plan
from ride_ppd.common import BYTES

RAW=BASE/"raw"


class Recorded(unittest.TestCase):
    def test_grid_plan(self):
        check_plan(json.loads((RAW/"plans/grid.json").read_bytes()))

    def test_repeated_traffic(self):
        from traffic import account,budget
        plan=json.loads((RAW/"plans/grid.json").read_bytes())
        rows=[account(*measure(RAW/f"out/grid00{i}")) for i in (0,1)]
        full,initial,rest,real=budget(plan,rows)
        self.assertEqual(full["bytes"]-initial["bytes"],rest["bytes"])
        self.assertEqual(rest["bytes"],6189682262016)
        self.assertEqual(real["measured_D_hits"],1920*8*BYTES)
        self.assertEqual(real["measured_written"],(2*1023+1151)*8*BYTES)
        rows[0]["D_hit_bytes"]-=BYTES
        with self.assertRaises(AssertionError):
            budget(plan,rows)

    def test_numeric(self):
        x=sum((probe(RAW/"out"/d) for d in ("packed","longkv")),[])
        self.assertEqual(sum(r["equal"] for r in x),832)
        self.assertTrue(any(r["D_chunks"]>1 for r in x))
        self.assertTrue(any(r.get("P_chunks",0)>1 for r in x))

    def test_aggregate(self):
        self.assertEqual(union([(12,17),(10,18),(14,22),(25,27)]),14)
        pd,st=[measure(RAW/f"out/grid00{i}") for i in (0,1)]
        matched([pd,st])
        self.assertGreater(pd[0]["both_sec"],0)
        self.assertEqual(pd[0]["size"],BYTES*8*4096)
        self.assertEqual(st[0]["size"],BYTES*8*1024)
        self.assertTrue(all(r["D_work"]==1152 and r["D_apc"]==1920
                            for r in st[1] if r["turn"]>1))
        b=endpoint(pd,st)
        self.assertLessEqual(b["pd_tps"],b["pd_full_tps_cap"])
        self.assertGreater(b["pd_best_block_tps_cap"],b["pd_full_tps_cap"])

    def test_session_critical_path(self):
        from completion import completion
        from ride_ppd.summarize import arm_summary
        runs=[arm_summary(*measure(RAW/"out/stable1r000"))]
        [x]=completion(RAW,runs)
        self.assertEqual(x["last_session"],86)
        secs=sum(x[k] for k in ("last_planned_s","last_dispatch_gaps_s",
                                "last_sum_ttft_s","last_sum_after_first_s"))
        self.assertAlmostEqual(x["seconds"],secs,places=8)
        self.assertAlmostEqual(x["seconds"],x["arrival_span_s"]+x["drain_s"],places=8)
        self.assertGreater(x["seconds"],x["KV_link_floor_s"])

    def test_measured_resident_transfer(self):
        from resident_check import check, numerical
        rows=numerical(RAW)
        self.assertEqual(sum(x.get("wire_bytes",0) for x in rows),1834549248)
        for arm,other in [("cutpaste000","test2r001"),("cutshare000","stable1r000")]:
            compact=check(RAW,arm)
            full=measure(RAW/"out"/other)
            matched([full,compact])
            self.assertEqual(full[0]["size"]-compact[0]["size"],
                             BYTES*sum(x["D_apc"]+1 for x in full[1]))
            # Replacing the tested interval with an old full-prefix start
            # would duplicate traffic even if all requests still completed.
            r,e,m=read(RAW/"out"/arm)
            next(x for x in e if x["event"]=="stage" and x["wire_start"])["wire_start"]=0
            with self.assertRaises(AssertionError):
                audit(r,e,m)

    def test_interval_modes(self):
        from ride_ppd.common import wire_interval,wire_size
        for hist in (0,1,127,128,129,255,256,257,2048,4097):
            for add in (2,16,1024):
                n=hist+add
                tag={"n":n}
                self.assertEqual(wire_interval(tag),(0,n))
                self.assertEqual(wire_size(tag),n*BYTES)
                tag["resident_history"]=hist
                start=(max(0,hist-1)//128)*128
                self.assertEqual(wire_interval(tag),(start,n-1))
                self.assertEqual(wire_size(tag),(n-1-start)*BYTES)
        with self.assertRaises(ValueError):
            wire_interval({"n":129,"resident_history":129})
        with self.assertRaises(ValueError):
            wire_interval({"n":1,"resident_history":0})

    def test_diagnostic_cannot_pass_as_full(self):
        rows,events,m=read(RAW/"out/grid000")
        m["status"]["transport"]="resident_suffix"
        next(e for e in events if e["event"]=="begin")["transport"]="resident_suffix"
        with self.assertRaises((AssertionError,KeyError)):
            audit(rows,events,m)
        old={r["id"]:r for r in rows}
        for e in events:
            if e["event"] in ("send","recv","stage"):
                r=old[e["rid"]]
                lo=max(0,r["hist"]-1)//128*128
                e.update(wire_start=lo,wire_end=r["n"]-1,size=(r["n"]-lo-1)*BYTES)
        p,f=audit(rows,events,m)
        self.assertEqual(p["size"],sum(x["D_ext"] for x in f)*BYTES)
        next(e for e in events if e["event"]=="stage")["wire_start"]+=1
        with self.assertRaises(AssertionError):
            audit(rows,events,m)

    def test_misreported_copy(self):
        for kind,key in (("recv","size"),("load","copied"),("send","rate"),("finish","preemptions")):
            with self.subTest(event=kind):
                records=read(RAW/"out/grid000")
                next(e for e in records[1] if e["event"]==kind)[key]+=1
                with self.assertRaises(AssertionError):
                    audit(*records)

    def test_wrong_prefix_and_paired_input(self):
        r,e,m=read(RAW/"out/grid001")
        next(row for row in r if row["turn"]==2)["prefix"]="invalid"
        with self.assertRaises(AssertionError):
            audit(r,e,m)
        pd,st=[measure(RAW/f"out/grid00{i}") for i in (0,1)]
        st[1][-1]["added"]="invalid"
        with self.assertRaises(AssertionError):
            matched([pd,st])

    def test_missing_history(self):
        rows,events,m=read(RAW/"out/grid001")
        for e in events:
            if e["event"]=="step" and e["apc"]==1920:
                e["apc"]-=128
                break
        with self.assertRaises(AssertionError):
            audit(rows,events,m)


@unittest.skipUnless(importlib.util.find_spec("aiohttp"), "Needs aiohttp client")
class ClientStream(unittest.IsolatedAsyncioTestCase):
    async def test_done_before_http_eof(self):
        import asyncio
        from unittest.mock import patch
        from aiohttp import web
        from ride_ppd import client
        transport=[]
        flush=[]
        async def completion(request):
            await request.read()
            transport.append(request.transport)
            body=web.StreamResponse()
            await body.prepare(request)
            frame=dict(choices=[dict(text="x",token_ids=[1])],
                       usage=dict(prompt_tokens=1,completion_tokens=1))
            await body.write(b"data: "+json.dumps(frame).encode()+b"\n\ndata: [DONE]\n\n")
            await asyncio.sleep(.05)
            flush.append(client.now())
            await body.write_eof()
            return body
        app=web.Application()
        app.router.add_post("/v1/completions",completion)
        runner=web.AppRunner(app)
        await runner.setup()
        try:
            site=web.TCPSite(runner,"127.0.0.1",0)
            await site.start()
            with patch.object(client,"URL","http://127.0.0.1:"+str(runner.addresses[0][1])):
                async with client.session() as cli:
                    for i in range(2):
                        r,*_=await client.submit(cli,"fixture",str(i),"s",1,[],[1],1,1)
                        self.assertTrue(r["ok"])
                        self.assertEqual(len(flush),i+1)
                        self.assertLess(r["end"],flush[i])
                        self.assertGreaterEqual(client.now(),flush[i])
            self.assertIs(transport[0],transport[1])
        finally:
            await runner.cleanup()


@unittest.skipUnless(importlib.util.find_spec("ppd"), "Requires the pinned upstream package")
class Upstream(unittest.TestCase):
    def test_boundaries(self):
        from ppd.optimizer import ppd_decision_engine as up
        for x in (1,512,513,4096,4097):
            for q in (0,.5,.75,1.5,3,7,17,18,19,100):
                for n,y in [*REST.values(),(63,256),(64,256),(257,5),(513,10)]:
                    self.assertEqual(discretize(x,n,y,q),
                        (up.classify_context_length(x),up.classify_workload(n,y),up.find_nearest_qps(q)))

    def test_only_measured_cells(self):
        from ride_ppd.policy import Policy, digest_table
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)
            # The upstream code has defaults for the other 179 entries.
            # Even a 16-token append must stop before making such a decision.
            for c in ("2P_2D","2P_2pD"):
                (path/c).mkdir()
                f=path/c/(c+"_large_huge_paste_1.json")
                data=json.loads((RAW/"out"/("grid000" if c=="2P_2D" else "grid001")/"summary.json").read_bytes())
                f.write_text(json.dumps(data))
            cfg=dict(table=str(path),table_sha256=digest_table(path),
                     subset=[["large","huge_paste",1]])
            with self.assertRaises(RuntimeError):
                Policy(dict(cfg,subset=[["small","small_bal",1]]))
            p=Policy(cfg)
            self.assertEqual(len(p.engine.lookup_table),1)
            for n,y,accepted in [(1024,32,True),(16,32,False)]:
                p.start("unit","dynamic",0)
                p.choose(dict(sid="A",n=1024,y=1024,turn=1,history=0),1)
                r=dict(sid="A",n=2048+n,y=y,turn=2,history=2048)
                if accepted:
                    self.assertTrue(p.choose(r,2)["local"])
                else:
                    with self.assertRaisesRegex(RuntimeError,"Unmeasured"):
                        p.choose(r,2)
                    self.assertEqual(sum(p.actions.values()),1)

    def test_bypass_and_missing(self):
        from ride_ppd.policy import Policy, digest_table
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            for label in ("2P_2D","2P_2pD"):
                (root/label).mkdir()
                for h in FIRST:
                    for w in REST:
                        for q in RATES:
                            p=root/label/f"{label}_{h}_{w}_{q}.json"
                            slow=label=="2P_2pD" and q<=4
                            ttft=1 if label=="2P_2D" else (2 if slow else .5)
                            p.write_text(json.dumps({"turn2":{"avg_ttft_ms":ttft,"avg_tpot_ms":1.0},
                                                     "success_rate":1.0}))
            cfg=dict(table=str(root),table_sha256=digest_table(root))
            policy=Policy(cfg)
            for mode in ("dynamic","source"):
                policy.start("unit",mode,0)
                a=policy.choose(dict(sid="X",n=128,y=128,turn=1,history=0),1)
                b=policy.choose(dict(sid="X",n=272,y=32,turn=2,history=256),2)
                self.assertFalse(a["local"])
                self.assertEqual(a["lane"],b["lane"])
                self.assertEqual(b["local"],mode=="source")
                self.assertTrue(b["default512"])
                self.assertEqual(tuple(b["key"]),("small","small_bal",1))
                self.assertEqual(b["score"],-1)
                for i in range(8):
                    policy.choose(dict(sid=str(i),n=4000,y=500,turn=1,history=0),3)
                c=policy.choose(dict(sid="0",n=5100,y=32,turn=2,history=4500),4)
                self.assertTrue(c["local"])
                self.assertEqual(c["rule"],"borrow")
                self.assertEqual(c["key"],("large","huge_paste",10))
            p.unlink()
            with self.assertRaises(AssertionError):
                Policy(cfg)
            cfg.update(table_sha256=digest_table(root))
            with self.assertRaises(RuntimeError):
                Policy(cfg)


if __name__=="__main__":
    unittest.main()
