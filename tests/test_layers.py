"""End-to-end post-selection checks with constructed orders and no CUDA calls."""
from copy import deepcopy
import json
import unittest

from padding_your_kernel.layers import measured_report
from padding_your_kernel.model import analyze, prepare


CONFIG = dict(preset="MVT", rows=512, width=512, block=256)
CONDITIONS = dict(
    mapping="rtx4060ti", fixed_warp_assignment=True, target_read_coverage=True,
    supply=dict(domains=2,capacity_bytes=131072,extra_first_hits=[0,0]),
    translation=dict(window_bytes=4096, capacity=34, initial_hits=0, order="warp", interference=0),
)


def capture(report):
    # Two CTAs, four schedulers each, one examined pass per side.
    def cell(b,n):
        return dict(passes=1,sm_count=2,active=8*b,issue=40,warps=16*b,waiting=8*b,
                    warps_max=2*b,waiting_max=b,global_read=262244,l1_miss=40000-n,
                    resources=dict(first=2,total=2,first_max=1,total_max=1),
                    scheduler_peaks=dict(active_max=b,issue_max=5,schedulers_per_sm=4,
                                         max_warps_per_scheduler=12),
                    l2_read=40000,l2_miss=4000,
                    l2_instances=dict(count=2,read_min=20000,read_max=20000,
                                      miss_min=2000,miss_max=2000))

    def pair(order):
        return dict(order=order,bases={report["target"]:4096},
                    counts={"0":cell(12,0),"64":cell(16,500)})
    return dict(status="ok",samples=[pair([0,64]),pair([64,0])])


class LayersTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.case, cls.params = prepare(dict(CONFIG, conditions=CONDITIONS))
        cls.doc = analyze(cls.params)
        cls.stats = dict(direction="slower",device=dict(device="NVIDIA GeForce RTX 4060 Ti"))

    def measured(self, counters, stats=None):
        layers = list(self.doc["layers"])
        result = measured_report(self.case,self.doc,counters,stats or self.stats,layers)
        json.dumps(result,allow_nan=False)
        return result,layers

    def test_static_selection_and_projection(self):
        standard = analyze(CONFIG)
        self.assertEqual(self.doc["pad"],64)
        self.assertEqual(standard["selection"],self.doc["selection"])
        self.assertEqual(standard["geometry"],self.doc["geometry"])
        detail = self.doc["four_layers"]
        self.assertFalse(standard["four_layers"]["cache"]["placements"])
        self.assertEqual(detail["cache"]["placements"][0]["equal_size_changes"]["larger"],384)
        self.assertEqual(detail["service"]["translations"][0]["baseline"]["misses"],[256,256])
        self.assertNotIn("measurement",self.doc)
        self.assertEqual(len(self.doc["layers"]),4)
        json.dumps(self.doc,allow_nan=False)

    def test_profiles_and_static_cache_are_separate(self):
        original = deepcopy(self.doc)
        detail,layers = self.measured(capture(self.doc))
        self.assertEqual(self.doc,original)
        self.assertEqual(len(detail["cache"]["placements"]),2)
        self.assertEqual(detail["cache"]["placements"][1]["base"],4096)
        self.assertEqual(detail["cache"]["orders"][0]["counts"]["target_delta"],[-600,-400])
        self.assertEqual(detail["cache"]["orders"][1]["conditional"]["status"],"ok")
        self.assertIn("fixed",detail["scheduler"]["orders"][0])
        self.assertIn("正序",layers[1])
        self.assertIn("逆序",layers[2])
        for item in detail["service"]["orders"]:
            self.assertEqual(item["translation_index"],1)
            self.assertTrue(item["active_max"]["RM"]["excluded"])
            self.assertIn("per_cta",item["empty"]["translation"])

    def test_independent_gates_and_mismatched_device(self):
        data = capture(self.doc)
        data["samples"][0]["counts"]["0"]["passes"] = 2
        data["samples"][1]["counts"]["0"]["issue"] -= 1
        r,_ = self.measured(data,dict(direction="slower",device=dict(device="other")))
        self.assertEqual(r["cache"]["orders"][0]["excluded"],["single_pass_unverified"])
        self.assertIn("counts",r["cache"]["orders"][1])
        self.assertEqual(len(r["cache"]["placements"]),1)
        self.assertEqual(r["scheduler"]["orders"][1]["reason"],"issue_mismatch")
        for item in r["service"]["orders"]:
            self.assertNotIn("active_max",item)

    def test_missing_base_inconclusive_time_and_no_coverage(self):
        data = capture(self.doc)
        data["samples"][0]["bases"] = {}
        r,_ = self.measured(data,dict(self.stats,direction="unresolved"))
        self.assertNotIn("counts",r["cache"]["orders"][0])
        self.assertNotIn("translation_index",r["service"]["orders"][0])
        self.assertIn("distribution",r["service"]["orders"][1])
        self.assertNotIn("empty",r["service"]["orders"][1])
        report = analyze(CONFIG)
        r = measured_report(self.case,report,data,self.stats,list(report["layers"]))
        self.assertEqual(r["cache"]["orders"][1]["excluded"],["target_read_coverage_unknown"])
        self.assertNotIn("fixed",r["scheduler"]["orders"][1])

    def test_conditions_are_validated_before_any_worker(self):
        for bad in (None, {"base":123},{"fixed_warp_assignment":1},{"mapping":"other"},
                    {"translation":{"window_bytes":0}},{"supply":CONDITIONS["supply"]},
                    {"translation":{"window_bytes":4096,"capacity":4,"interference":1}}):
            with self.subTest(bad=bad),self.assertRaises(ValueError):
                prepare(dict(CONFIG,conditions=bad),live=True)
        for request in (dict(preset="nn"),dict(CONFIG,max_pad=0)):
            doc = analyze(dict(request,conditions=CONDITIONS))
            self.assertFalse(doc["four_layers"]["cache"]["orders"])
            self.assertFalse(doc["four_layers"]["service"]["translations"])
