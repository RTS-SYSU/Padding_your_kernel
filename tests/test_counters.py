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

    def _raw_pair(self, changes=None, units=None):
        # Eight SMs, four schedulers/SM, four L2 instances. Use explicit
        # base units, including the zero-minimum and two-decimal cases.
        fields = {"ID":"", "Process ID":"", "Kernel Name":"", "Grid Size":"",
                  "Block Size":"", "CC":"", "Stream":"", counters.PASSES:"pass"}
        values = dict(zip(fields, [0,123,"mvt_kernel1","(16, 1, 1)","(256, 1, 1)","8.9",7,1]))
        for key,value in zip(counters._ATTR, [8,4,12]):
            fields[key],values[key] = "",value
        for k,numbers in (("active",(320,8,12,10)),("issue",(128,3,5,4)),
                          ("warps",(640,16,24,20)),("waiting",(255,0,10,"7.97")),
                          ("l2_read",(400,98,102,100)),("l2_miss",(40,8,12,10))):
            _,_,metric,unit = counters.METRICS[k]
            for suffix,v in zip(("sum","min","max","avg"),numbers):
                name = metric.removesuffix(".sum")+"."+suffix
                fields[name],values[name] = unit,v
        for metric in ("sm__ctas_launched","sm__ctas_launched_total"):
            for suffix,value in (("sum",16),("max",2)):
                fields[metric+"."+suffix],values[metric+"."+suffix] = "block",value
        buf = StringIO()
        writer = csv.DictWriter(buf, fieldnames=fields, quoting=csv.QUOTE_ALL)
        writer.writeheader()
        writer.writerows([fields | (units or {}), values, values | {"ID":1} | (changes or {})])
        return buf.getvalue()

    def test_preserves_same_pass_peaks_and_instance_counts(self):
        counts = counters.parse_csv(self._raw_pair(), self.case, self.prior, [0,64])
        cell = counts["64"]
        self.assertEqual(cell["sm_count"],8)
        self.assertEqual(cell["resources"],dict(first=16,first_max=2,total=16,total_max=2))
        self.assertEqual(cell["scheduler_peaks"],dict(active_max=12,issue_max=5,
                         schedulers_per_sm=4,max_warps_per_scheduler=12))
        self.assertEqual((cell["warps_max"],cell["waiting_max"]),(24,10))
        self.assertEqual(cell["l2_instances"],dict(count=4,miss_min=8,miss_max=12,
                                                    read_min=98,read_max=102))

    def test_invalid_or_missing_rollups_do_not_borrow_from_another_layout(self):
        for changes,field in (({counters.PASSES:2},"resources"),
                              ({"sm__ctas_launched_total.sum":15},"scheduler_peaks"),
                              ({"smsp__issue_active.max":2},"scheduler_peaks"),
                              ({"smsp__warps_active.max":"N/A"},"warps_max"),
                              ({"smsp__warps_issue_stalled_long_scoreboard_pipe_l1tex.avg":8},
                               "waiting_max"),
                              ({"lts__t_sectors_srcunit_tex_op_read_lookup_miss.max":4},
                               "l2_instances")):
            with self.subTest(changes=changes):
                pair = counters.parse_csv(self._raw_pair(changes),self.case,self.prior,[64,0])
                self.assertIn(field,pair["64"])
                self.assertNotIn(field,pair["0"])
                self.assertEqual(pair["0"]["waiting"],255)
        raw = self._raw_pair(units={"smsp__cycles_active.max":"warp"})
        self.assertNotIn("scheduler_peaks", counters.parse_csv(raw,self.case,self.prior,[0,64])["0"])

    def test_zero_misses_require_a_separate_instance_count(self):
        changes = {"lts__t_sectors_srcunit_tex_op_read_lookup_miss."+k:0
                   for k in ("sum","min","max","avg")}
        pair = counters.parse_csv(self._raw_pair(changes),self.case,self.prior,[0,64])
        self.assertEqual(pair["64"]["l2_instances"]["count"],4)
        self.assertEqual(pair["64"]["l2_instances"]["miss_max"],0)
        changes["lts__t_sectors_srcunit_tex_op_read.avg"] = "N/A"
        pair = counters.parse_csv(self._raw_pair(changes),self.case,self.prior,[0,64])
        self.assertNotIn("l2_instances",pair["64"])
        self.assertIn("scheduler_peaks",pair["64"])

    def test_rejects_cross_device_or_stream_pairs_and_duplicate_headers(self):
        for raw in (self._raw_pair({"Stream":8}), self._raw_pair({counters._ATTR[1]:2}),
                    self._raw_pair().replace("smsp__cycles_active.max","smsp__cycles_active.sum")):
            with self.assertRaises(ValueError):
                counters.parse_csv(raw,self.case,self.prior,[0,64])
        receipt = dict(self.prior,device=dict(self.prior["device"],multiprocessors=12))
        with self.assertRaises(ValueError):
            counters.parse_csv(self._raw_pair(),self.case,receipt,[0,64])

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
