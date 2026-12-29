"""End-to-end post-selection checks with constructed orders and no CUDA calls."""
from copy import deepcopy
import json
import unittest

from padding_your_kernel.layers import measured_report
from padding_your_kernel.model import analyze, prepare


CONFIG = dict(preset="MVT", rows=2, width=39, block=1, line_bytes=512)
CONDITIONS = dict(
    mapping=dict(indexing="modulo",groups=256,ways=4,line_bytes=128), fixed_warp_assignment=True, target_read_coverage=True,
    supply=dict(domains=2,capacity_bytes=131072,extra_first_hits=[0,0]),
    translation=dict(window_bytes=4096, capacity=34, initial_hits=0, order="warp", interference=0),
)


def capture(report):
    # Two CTAs, four schedulers each, one examined pass per side.
    def cell(b,n):
        return dict(passes=1,sm_count=2,active=8*b,issue=40,warps=16*b,waiting=8*b,
                    warps_max=2*b,waiting_max=b,global_read=80,l1_miss=35-n,
                    resources=dict(first=2,total=2,first_max=1,total_max=1),
                    scheduler_peaks=dict(active_max=b,issue_max=5,schedulers_per_sm=4,
                                         max_warps_per_scheduler=12),
                    l2_read=40000,l2_miss=4000,
                    l2_instances=dict(count=2,read_min=20000,read_max=20000,
                                      miss_min=2000,miss_max=2000))

    def pair(order):
        return dict(order=order,bases={report["target"]:4096},
                    counts={"0":cell(12,0),"1":cell(16,5)})
    return dict(status="ok",samples=[pair([0,1]),pair([1,0])])


class LayersTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.case, cls.params = prepare(dict(CONFIG, conditions=CONDITIONS))
        cls.doc = analyze(cls.params)
        cls.stats = dict(direction="slower",device=dict(device="Synthetic"))

    def measured(self, counters, stats=None):
        layers = list(self.doc["layers"])
        result = measured_report(self.case,self.doc,counters,stats or self.stats,layers)
        json.dumps(result,allow_nan=False)
        return result,layers

    def test_static_selection_and_projection(self):
        standard = analyze(CONFIG)
        self.assertEqual(self.doc["pad"],1)
        self.assertIn("256 组、4 路组相联、每行 128 B", self.doc["layers"][1])
        self.assertNotIn("4060", self.doc["layers"][1])
        for preset in ("rtx4060ti","l1_xor_256x4_128b"):
            with self.assertRaises(ValueError):
                prepare(dict(CONFIG,conditions={"mapping":preset}))
        self.assertEqual(standard["selection"],self.doc["selection"])
        self.assertEqual(standard["geometry"],self.doc["geometry"])
        detail = self.doc["four_layers"]
        self.assertFalse(standard["four_layers"]["cache"]["placements"])
        self.assertEqual(detail["cache"]["placements"][0]["equal_size_changes"]["larger"],0)
        self.assertEqual(detail["service"]["translations"][0]["baseline"]["misses"],[2,2])
        self.assertNotIn("measurement",self.doc)
        self.assertEqual(len(self.doc["layers"]),4)
        json.dumps(self.doc,allow_nan=False)

    def test_no_prior_or_handwritten_recommendation(self):
        self.assertNotIn("pre_run",self.doc)
        self.assertNotIn("speedup",self.doc)
        self.assertNotIn("instruction_evidence",self.doc)
        no_pair=analyze(dict(preset="MVT", rows=2, width=40, block=1, conditions=CONDITIONS))
        self.assertEqual(no_pair["pad"],0)
        self.assertFalse(no_pair["four_layers"]["cache"]["placements"])
        self.assertEqual(no_pair["four_layers"]["reason"],"same_layout")

    def test_profiles_and_static_cache_are_separate(self):
        original = deepcopy(self.doc)
        detail,layers = self.measured(capture(self.doc))
        self.assertEqual(self.doc,original)
        self.assertEqual(len(detail["cache"]["placements"]),2)
        self.assertEqual(detail["cache"]["placements"][1]["base"],4096)
        self.assertEqual(detail["cache"]["orders"][0]["counts"]["target_delta"],[-7,-3])
        self.assertEqual(detail["cache"]["orders"][1]["conditional"]["status"],"ok")
        self.assertIn("fixed_exclusion",detail["scheduler"]["orders"][0])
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
        self.assertEqual(len(r["cache"]["placements"]),2)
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
        self.assertEqual(r["service"]["orders"][1]["reason"],"cache_excluded")

    def test_both_orders_require_matching_input_and_binary_for_order_effects(self):
        data = capture(self.doc)
        for sample in data["samples"]:
            sample.update(device="d",name="same",seed=3,grid=[2,1],block=[1,1],pad=1,cubin="c",
                          input_sha256={"x":"abc"},output={"y":"xyz"})
        for sample, values in zip(data["samples"], ((12,28),(25,16))):
            for pad, value in enumerate(values):
                sample["counts"][str(pad)]["dram_write"] = value
        data["samples"][1]["bases"]={self.doc["target"]:8192}
        detail,layers = self.measured(data)
        pair = detail["order_comparison"]
        self.assertFalse(pair["equal_bases"])
        self.assertEqual(pair["metrics"]["dram_write"]["later_minus_first"],[13,12])
        self.assertIn("反号",layers[3])
        data["samples"][1]["input_sha256"]={"x":"other"}
        detail,_ = self.measured(data)
        self.assertEqual(detail["order_comparison"]["excluded"],"run_identity_unverified")
        data["samples"][0]["counts"]["1"]["restores"]=1
        detail,_=self.measured(data)
        self.assertEqual(detail["orders"][0]["excluded"],"cta_restored")
        self.assertEqual(detail["wait_summary"]["strict_support"],1)
        self.assertEqual(detail["order_comparison"]["excluded"],"two_eligible_orders_required")

    def test_conditions_are_validated_before_any_worker(self):
        for bad in (None, {"base":123},{"fixed_warp_assignment":1},{"mapping":"other"},
                    {"translation":{"window_bytes":0}},{"supply":CONDITIONS["supply"]},
                    {"translation":{"window_bytes":4096,"capacity":4,"interference":1}}):
            with self.subTest(bad=bad),self.assertRaises(ValueError):
                prepare(dict(CONFIG,conditions=bad),live=True)
        for request in (dict(preset="nn"),dict(CONFIG,max_pad=0)):
            doc = analyze(dict(request,conditions=CONDITIONS))
            self.assertNotIn("pre_run",doc)
            self.assertFalse(doc["four_layers"]["cache"]["orders"])
            self.assertFalse(doc["four_layers"]["service"]["translations"])

    def test_custom_geometry_changes_placement_only(self):
        for groups,ways,size in ((256,4,128),(128,8,64),(32,1,32),(64,2,256)):
            mapping = dict(indexing="modulo",groups=groups,ways=ways,line_bytes=size)
            with self.subTest(mapping=mapping):
                doc = analyze(dict(CONFIG,conditions=dict(mapping=mapping)))
                self.assertEqual(self.doc["selection"],doc["selection"])
                self.assertEqual(self.doc["peak_bounds_bytes"],doc["peak_bounds_bytes"])
                layout, = doc["four_layers"]["cache"]["placements"]
                self.assertEqual(layout["mapping"]["xor_masks"],[])
                self.assertNotIn("adjacent",layout["baseline"])
                self.assertNotIn("window_repeat_capacity",layout)
                self.assertNotIn("adjacent_changes",layout)
                self.assertEqual(layout["position_unit"],"warp_request")
                self.assertEqual(layout["baseline"]["peak_bytes"],size)
                self.assertEqual(layout["joint_reuse"]["basis"],"cta_repeated_support")
                self.assertEqual(layout["equal_size_changes"]["smaller"],0)
                for key,value in mapping.items():
                    self.assertEqual(layout["mapping"][key],value)
                self.assertIn("取模",doc["layers"][1])
        # Explicit hypothetical mapping can use any verified profile address.
        data = capture(doc)
        r = measured_report(self.case,doc,data,dict(self.stats,device=dict(device="other")),
                            list(doc["layers"]))
        self.assertEqual(r["cache"]["placements"][1]["base"],4096)
        self.assertEqual(r["cache"]["placements"][1]["mapping"]["line_bytes"],256)

    def test_reject_invalid_geometry_and_unverified_xor(self):
        valid = dict(indexing="modulo",groups=256,ways=4,line_bytes=128)
        for diff in (dict(groups=0),dict(ways=-1),dict(line_bytes=48),dict(groups=True),
                     dict(indexing="xor"),dict(xor_masks=[15]),dict(ways=1.5)):
            with self.subTest(diff=diff),self.assertRaises(ValueError):
                prepare(dict(CONFIG,conditions=dict(mapping=valid|diff)),live=True)
