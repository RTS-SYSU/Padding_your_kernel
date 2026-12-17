"""No GPU required. NCU and CUDA timing are independent evidence sources."""
import csv
from io import StringIO
import unittest
from unittest.mock import patch
from padding_your_kernel import counters
from padding_your_kernel.model import prepare, analyze


class CounterTests(unittest.TestCase):
    def setUp(self):
        self.case, self.params = prepare({"preset":"MVT"})
        self.prior = {"pad":64, "pid":123, "device":{"compute_capability":"8.9"}}
        buf = StringIO()
        writer = csv.writer(buf, quoting=csv.QUOTE_ALL)
        writer.writerow(["ID","Process ID","Kernel Name","Grid Size","Block Size","CC",
                         counters.PASSES, counters.METRICS["l1_miss"][2]])
        writer.writerow([""]*6 + ["pass","sector"])
        for i, value in enumerate(["1,400","N/A"]):
            writer.writerow([i,123,"mvt_kernel1","(16, 1, 1)","(256, 1, 1)","8.9",1,value])
        self.output = "==PROF== Connected\n"+buf.getvalue()

    def test_reverse_uses_launch_order_and_preserves_missing_values(self):
        counts = counters.parse_csv(self.output, self.case, self.prior, [64,0])
        self.assertEqual(counts["64"]["l1_miss"], 1400)
        self.assertIsNone(counts["0"]["l1_miss"])
        self.assertIsNone(counts["0"]["global_read"])
        for invalid in (self.output.replace("kernel1","kernel2"),self.output.replace("123","9"),
                        self.output.replace("256","512"),self.output.splitlines()[0]):
            with self.assertRaises(ValueError):
                counters.parse_csv(invalid,self.case,self.prior,[0,64])

    def collect(self, capture):
        with patch.object(counters,"_executable",return_value="ncu"), \
                patch.object(counters,"_capture",side_effect=capture):
            return counters.collect(self.case,self.params,self.prior,lambda *_:None)

    def test_second_order_failure_keeps_no_misleading_pair(self):
        result = self.collect([{"order":[0,64]}, RuntimeError("permission denied")])
        self.assertEqual(result["status"],"unavailable")
        self.assertFalse(result["rows"])
        self.assertIn("permission",result["message"])

    def test_joint_direction_and_disagreement_are_separate(self):
        def capture(exe, case, params, prior, order):
            before = dict.fromkeys(counters.METRICS, 100)
            before.update(passes=1, active=500, issue=100, warps=900)
            after = dict(before, waiting=75, l1_miss=50, active=450,
                         dram_read=90 if order[0] else 110)
            return dict(order=order,counts={"0":before,"64":after})
        result = self.collect(capture)
        self.assertEqual(result["status"],"ok")
        static = analyze(self.params)
        texts = counters.explain(static,result,dict(direction="faster"))
        self.assertIn("仅支持相关性",texts[2])
        self.assertIn("变化不一致",texts[3])
        self.assertNotIn("仅支持相关性",static["layers"][2])
        result["single_pass"] = False
        self.assertNotIn("仅支持相关性",counters.explain(static,result,dict(direction="faster"))[2])

    def test_single_layout_has_no_comparison(self):
        self.prior["pad"] = None
        self.case, self.params = prepare({"preset":"nn"})
        data = dict.fromkeys(counters.METRICS,0)
        result = self.collect([dict(order=[0],counts={"0":dict(data, passes=1)})])
        self.assertEqual(result["rows"][0]["baseline"],[0])
        self.assertFalse(result["rows"][0]["candidate"])
        self.assertNotIn("均下降","".join(counters.explain(analyze(self.params),result,{})))
