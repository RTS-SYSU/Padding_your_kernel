"""Static-only checks for instruction projection, decision and reuse placement."""
import sys
from unittest import TestCase
from unittest.mock import patch

from padding_your_kernel._core.cache_mapping import CacheMap
from padding_your_kernel._core.certify.binding import ReadOrder
from padding_your_kernel._core.certify.competition import competition, outside_bound
from padding_your_kernel._core.model import Matrix, Access, Launch, Phase
from padding_your_kernel.layers import evidence_report, measured_report, validate_conditions
from padding_your_kernel.model import analyze, prepare


class ReceiptTests(TestCase):
    def test_different_or_missing_binary_does_not_support_target_misses(self):
        opt=dict(preset="MVT",rows=2,width=39,block=1,line_bytes=512,conditions=dict(target_read_coverage=True))
        case,params=prepare(opt)
        doc=analyze(params)
        def sample(order):
            c=dict(passes=1,global_read=78,l1_miss=35,
                   resources=dict(first=2,total=2,first_max=1,total_max=1))
            return dict(order=order,counts={"0":c,"1":c},bases={case["target"]:4096})
        a,b=sample([0,1]),sample([1,0])
        a["cubin"]="other"
        data=dict(status="ok",samples=[a,b])
        verified=evidence_report(case,doc,data,[dict(cubin="here")])
        check=measured_report(case,verified,data,{},list(doc["layers"]))
        self.assertEqual(check["image_check"],"different")
        f,r=check["cache"]["orders"]
        self.assertEqual(f["excluded"],["instruction_image_mismatch"])
        self.assertEqual(r["excluded"],["instruction_image_unverified"])
        b["cubin"]="here"
        check=measured_report(case,verified,data,{},list(doc["layers"]))
        f,r=check["cache"]["orders"]
        self.assertNotIn("counts",f)
        self.assertEqual(r["counts"]["target_delta"],[0,0])


class JointReuse(TestCase):
    def test_conditional_options_and_isolation(self):
        cfg = dict(indexing="modulo",groups=8,ways=2,line_bytes=64,slices=2)
        for bad in (dict(mapping=dict(cfg,slices=3)),dict(mapping=dict(cfg,groups=4096,slices=4096)),
                    dict(slice_capacity=1), dict(mapping=cfg,eviction_min=1),
                    dict(mapping=cfg,eviction_min=3,target_read_coverage=True)):
            with self.assertRaises(ValueError):
                validate_conditions(bad)
        opts = dict(mapping=cfg,eviction_min=2,target_read_coverage=True,slice_capacity=4)
        args = dict(preset="MVT",rows=2,width=39,block=1,line_bytes=512)
        a,b = analyze(args),analyze(dict(args,conditions=opts))
        self.assertEqual((a["stability"],a["selection"]),(b["stability"],b["selection"]))
        [p] = b["four_layers"]["cache"]["placements"]
        self.assertEqual(p["joint_reuse"]["slices"],2)
        self.assertEqual(p["joint_reuse"]["line_bytes"],64)
        self.assertFalse(p["joint_reuse"]["writes_present"])
        self.assertNotIn("own_group_histogram",p)
        self.assertEqual(p["instruction_pressure"]["read_instructions"],78)
        self.assertEqual(outside_bound([(1,3),(3,7)],2,9,10)["external_gaps_min"],2)

    def test_distinct_warp_gaps_include_only_reusable_tail_lines(self):
        # Two warps share the same 32 rows. Each can pick another line only
        # if that line has two adjacent active columns within one sector.
        for width in (33, 34):
            m = Matrix("m", 32, width)
            loads = tuple(Access(m,"ld",axis,"t") for axis in ("x","y"))
            launch = Launch((32,2), (1,16), (0,32,0,32), (Phase(width,loads),))
            result = competition(launch, m, 96-width, baseline_pad=64-width,
                                 order=ReadOrder.batches([2],width), mapping=CacheMap(64,8))
            if result["independent_status"] == "numpy_unavailable":
                self.skipTest("independent warp reduction requires NumPy")
            for side,pitch in (("baseline",64), ("candidate",96)):
                tags = {(r*pitch+c)//32 for r in range(m.rows)
                        for c in range(width-1) if c//8 == (c+1)//8}
                independent = result["independent"][side]
                self.assertEqual(result[side]["peak_tags"], 32)
                self.assertEqual(independent["slice"]["peak"], len(tags))
                self.assertEqual(independent["slot"]["peak"], len(tags))
                self.assertEqual(independent["after_ways"]["bounds"], [len(tags)]*2)
                for x,y in independent["slice"]["columns"]:
                    self.assertTrue(y == x+1 < width and x//8 == y//8)

    def test_no_array_dependency_fallback_and_joint_deficit(self):
        m = Matrix("m",4,32)
        launch = Launch((4,1),(1,1),(0,4,0,1),(Phase(3,(Access(m,"ld","x","t"),)),))
        args = dict(mapping=CacheMap(2,2,slice_masks=(1,)),order=ReadOrder.batches([1],3),
                    slice_capacity=2)
        result = competition(launch,m,32,**args)
        with patch.dict(sys.modules):
            sys.modules.pop("padding_your_kernel._core.certify.row_cuts",None)
            sys.modules["numpy"] = None
            plain = competition(launch,m,32,**args)
        for key in ("baseline","candidate","cuts"):
            self.assertEqual(plain[key],result[key])
        self.assertIsNone(plain["independent"])
        self.assertEqual(plain["independent_status"], "numpy_unavailable")
        self.assertFalse(plain["positions"]["forward"]["holds"])
        self.assertTrue(plain["positions"]["reverse"]["holds"])
        self.assertEqual(plain["candidate"]["joint_unplaced"],4)
        self.assertEqual(plain["candidate"]["group_unplaced"],4)
