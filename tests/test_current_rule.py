"""Small anonymous certificates and synthetic order checks, independent of CUDA."""
from copy import deepcopy
import json
from pathlib import Path
from unittest import TestCase

from padding_your_kernel._core import api, decision
from padding_your_kernel._core.map_io import audit
from padding_your_kernel.launch_audit import compare
from padding_your_kernel.live_wait import link
from padding_your_kernel.server import _interactive_maps


def pair():
    # Two requests, each touching one word of row 1. They straddle a line at p=0.
    return dict(matrix=dict(rows=2, width=8), block=[64, 1], grid=[1, 1],
                accesses=[dict(kind="ld", row="1", col="3+tx//32")],
                sector_bytes=4, line_bytes=16, geometries=[], max_pad=1)


class CurrentRule(TestCase):
    def test_q_is_strict_while_v_and_d_are_equal(self):
        cfg = pair()
        selected = api.select(cfg, audit=True)
        why = decision.describe(selected)
        self.assertEqual((why["pad"], why["reasons"]), (1, ["Q"]))
        self.assertEqual(why["qualification"]["Q"],
                         [dict(axis="Q", before=2, after=1, field="cardinality", requests=2)])
        self.assertEqual(why["pool"], "R")
        report = audit(cfg, [0, 1])
        self.assertEqual(report["rationale"], why)
        self.assertEqual(why["proof_sha256"], api.digest(selected["access_proof"]))
        self.assertEqual(report["comparisons"]["rows"][1]["V"]["relation"], "equivalent")
        self.assertEqual(report["comparisons"]["rows"][1]["D_vs_base"], "equal")
        self.assertEqual(api.select(dict(cfg, max_pad=0))["pad"], 0)
        self.assertIsNone(api.select(dict(independent_pitch=False))["pad"])

    def test_geometry_is_a_set_and_web_rejects_overflow_without_truncation(self):
        a = dict(groups=256, ways=4, slices=4)
        b = dict(groups=32, ways=2, slices=2)
        cfg = pair()
        results = []
        for hs in ([a, b], [b, a, a]):
            entry = _interactive_maps(dict(cfg, geometries=hs))
            results.append(audit(entry)["rationale"])
        self.assertEqual(results[0], results[1])
        with self.assertRaises(ValueError):
            _interactive_maps(dict(cfg, geometries=[dict(a, groups=2**32)]))
        with self.assertRaises(ValueError):
            _interactive_maps(dict(cfg, geometries=[dict(a, groups=3)]))

    def test_launch_intersection_checks_each_declaration(self):
        root = Path(__file__).resolve().parents[1] / "configs/expressions"
        cases = [json.loads((root / f"two-rows-{t}.json").read_bytes()) for t in ("wide", "tall")]
        for cfg in cases:
            cfg.update(geometries=[dict(groups=g, ways=4, slices=4) for g in (32, 256)])
        result = compare(cases, minimal=True)
        self.assertEqual(result["tied_V_Q0_and_selected_D"]["common"], [40])
        self.assertEqual(result["obligations"]["minimal_conflicts"], [])

    def test_per_block_footprint_and_sharing_are_distinct(self):
        cfg = dict(accesses=[dict(col="24+8*((tx//32)%2)", kind="ld", row="bx")],
                   block=[128, 1], grid=[2, 1], matrix=dict(rows=2, width=64), max_pad=8)
        f = audit(cfg)["rationale"]
        self.assertEqual((f["pad"], f["reasons"]), (8, ["block_footprint"]))
        base = dict(pair(), block=[129, 1])
        for col, tail, expected in (("3+(tx//32)%2", "0", 1), ("4*((tx//32)%2)", "3", 0)):
            cfg = dict(base, accesses=[
                dict(kind="ld", row="1", col=col, where="tx<128 and tx%32==0"),
                dict(kind="ld", row="1", col=tail, where="tx==128")])
            k = audit(cfg)["rationale"]
            self.assertEqual(k["pad"], expected)
            self.assertEqual(k["reasons"], ["co_location"] if expected else [])
            if expected:
                witness = k["qualification"]["co_location"]
                self.assertEqual(witness["baseline"], witness["selected"])
                self.assertTrue(witness["merge"])


class CurrentWaiting(TestCase):
    def setUp(self):
        self.report = dict(audit(pair()), target="matrix", parameters=dict(base=0))
        self.detail = dict(conditions={}, order_comparison=dict(equal_bases=True),
                           orders=[dict(order="forward"), dict(order="reverse")])
        old = dict(active=10, issue=5, warps=20, waiting=15,
                   scheduler_peaks=dict(max_warps_per_scheduler=2, active_max=10,
                                        issue_max=5, schedulers_per_sm=2),
                   sm_count=1, warps_max=20, global_read=12, global_write=2,
                   l1_miss=4, l2_read=4, l2_miss=1, dram_read=32, dram_write=0)
        item = dict(bases={"matrix":4096}, input_sha256={"matrix":"a"*64},
                    output={"y":"c"*64}, cubin="b"*64, counts={"0":old, "1":dict(old, waiting=0)})
        self.samples = [dict(deepcopy(item), order=seq) for seq in ([0,1], [1,0])]

    def measure(self):
        return link(self.report, self.samples, self.detail)

    def test_no_order_reversal_or_source_inference_from_totals(self):
        before = deepcopy(self.report)
        result = self.measure()
        self.assertEqual(self.report, before)
        self.assertEqual(result["joint"]["X"]["by_order"], [[-5,-5], [-5,-5]])
        self.assertFalse(result["changes_selection"])
        self.assertFalse(result["static_joint"])
        for item in result["orders"].values():
            self.assertEqual(item["source"]["excluded"], "no_split")
            self.assertTrue(item["quantities"]["tests"]["traffic"]["bounded_rejected"])
            self.assertNotIn("fixed_X", item["fields"])
        self.detail["conditions"]["fixed_warp_assignment"] = True
        self.assertIn("fixed_X", self.measure()["joint"])

    def test_observation_failures_do_not_create_or_pool_counts(self):
        self.detail["order_comparison"]["equal_bases"] = False
        self.assertFalse(self.measure()["joint"])
        self.detail["order_comparison"]["equal_bases"] = True
        self.samples[0]["counts"]["0"].pop("waiting")
        self.assertEqual(self.measure()["orders"]["forward"]["excluded"], "insufficient_population")
        self.assertFalse(self.measure()["joint"])
        self.detail["orders"][1]["excluded"] = "capture_failed"
        self.assertEqual(self.measure()["orders"]["reverse"], dict(excluded="capture_failed"))

    def test_conflicting_limits_and_invalid_cache_counts(self):
        self.samples[0]["counts"]["0"]["l1_miss"] = 13
        f = self.measure()["orders"]["forward"]
        self.assertIn("X", f["fields"])
        self.assertEqual(f["quantities"]["excluded"], "missing_cache_counts")
        self.samples[0]["counts"]["1"]["scheduler_peaks"] = dict(max_warps_per_scheduler=8)
        self.assertEqual(self.measure()["orders"]["forward"]["excluded"], "inconsistent_device_limits")
