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
