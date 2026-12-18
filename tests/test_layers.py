"""End-to-end post-selection checks with constructed orders and no CUDA calls."""
from copy import deepcopy
import json
import unittest

from padding_your_kernel.layers import measured_report, pre_run
from padding_your_kernel.model import analyze, prepare


CONFIG = dict(preset="MVT", rows=512, width=512, block=256)
CONDITIONS = dict(
    mapping="l1_xor_256x4_128b", fixed_warp_assignment=True, target_read_coverage=True,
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
        self.assertIn("256 组、4 路组相联、每行 128 B", self.doc["layers"][1])
        self.assertNotIn("4060", self.doc["layers"][1])
        _, legacy = prepare(dict(CONFIG,conditions={"mapping":"rtx4060ti"}))
        self.assertEqual(legacy["conditions"]["mapping"], CONDITIONS["mapping"])
        self.assertEqual(standard["selection"],self.doc["selection"])
        self.assertEqual(standard["geometry"],self.doc["geometry"])
        detail = self.doc["four_layers"]
        self.assertFalse(standard["four_layers"]["cache"]["placements"])
        self.assertEqual(detail["cache"]["placements"][0]["equal_size_changes"]["larger"],384)
        self.assertEqual(detail["service"]["translations"][0]["baseline"]["misses"],[256,256])
        self.assertNotIn("measurement",self.doc)
        self.assertEqual(len(self.doc["layers"]),4)
        json.dumps(self.doc,allow_nan=False)

    def test_pre_run_directions_are_conditional(self):
        bicg = analyze(dict(preset="BICG", rows=4096, width=4096, grid=16, block=256))
        self.assertEqual((bicg["pad"], bicg["pre_run"]["verdict"]), (64, "未定"))
        self.assertIn("D 从 30 降至 0", bicg["pre_run"]["explanation"])
        self.assertNotIn("speedup", bicg["pre_run"])
        hotspot = analyze(dict(preset="hotspot"))["pre_run"]
        self.assertEqual((hotspot["verdict"], hotspot["delta"]["ld_32"]), ("加速", [-6630, -6630]))
        self.assertEqual(analyze(CONFIG)["pre_run"]["verdict"], "未定")
        self.assertEqual(self.doc["pre_run"]["verdict"], "减速")
        self.assertEqual(self.doc["pre_run"]["delta"]["translation_misses"], [32, 32])
        mapping_only = analyze(dict(CONFIG, conditions={"mapping": CONDITIONS["mapping"]}))
        self.assertEqual(mapping_only["pre_run"]["verdict"], "未定")

    def test_pre_run_conflicting_or_inconclusive_evidence(self):
        doc = deepcopy(self.doc)
        tr, = doc["four_layers"]["service"]["translations"]
        for interval in ([-4, 2], [0, 32], [-5, 0], [0, 0]):
            with self.subTest(interval=interval):
                tr["miss_delta"] = interval
                self.assertEqual(pre_run(doc)["direction"], "unresolved")
        tr["miss_delta"] = [-5, -1]
        # Some cache tag deficits increase despite lower modeled translation demand.
        self.assertIn("容量缺口", pre_run(doc)["explanation"])
        self.assertEqual(pre_run(doc)["direction"], "unresolved")
        doc["four_layers"]["cache"]["placements"].clear()
        self.assertEqual(pre_run(doc)["direction"], "faster")
        tr["miss_delta"] = [1, 2]
        doc["geometry"]["flows"]["ld"]["32"]["delta"]["touches"] = -1000
        self.assertEqual(pre_run(doc)["direction"], "unresolved")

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
            self.assertEqual(doc["pre_run"]["verdict"], "未定")
            self.assertFalse(doc["four_layers"]["cache"]["orders"])
            self.assertFalse(doc["four_layers"]["service"]["translations"])

    def test_custom_geometry_changes_placement_only(self):
        for groups,ways,size in ((256,4,128),(128,8,64),(32,1,32),(64,2,256)):
            mapping = dict(indexing="modulo",groups=groups,ways=ways,line_bytes=size)
            with self.subTest(mapping=mapping):
                doc = analyze(dict(CONFIG,conditions=dict(mapping=mapping)))
                self.assertEqual(self.doc["selection"],doc["selection"])
                self.assertEqual(self.doc["peak_bytes"],doc["peak_bytes"])
                layout, = doc["four_layers"]["cache"]["placements"]
                self.assertEqual(layout["mapping"]["xor_masks"],[])
                self.assertEqual(layout["baseline"]["adjacent"]["peak_bytes"],512*size)
                self.assertEqual(layout["equal_size_changes"]["smaller"],1024)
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
