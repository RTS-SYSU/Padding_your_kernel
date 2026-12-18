"""No GPU required. NCU and CUDA timing are independent evidence sources."""
import csv
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from io import StringIO
import unittest
from unittest.mock import patch
from padding_your_kernel import cli, counters, live
from padding_your_kernel.model import prepare, analyze


class CounterTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        env = patch.dict(os.environ, PYK_CAPTURE_DIR=directory.name)
        env.start()
        self.addCleanup(env.stop)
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
        for metric, unit in counters.REQUESTED.items():
            fields.setdefault(metric, unit)
            values.setdefault(metric, 0)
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
        first = counters.parse_csv(self._raw_pair(), self.case, self.prior, [0,64])
        result = self.collect([dict(order=[0,64], counts=first), RuntimeError("permission denied")])
        self.assertEqual(result["status"],"partial")
        self.assertEqual(result["rows"][0]["baseline"],[0, None])
        self.assertEqual([a["valid"] for a in result["audit"]], [33,33,0,0])
        self.assertIn("permission",result["message"])
        report = live.profile(self.params, collector=lambda *a, **kw: result)
        orders = report["four_layers"]["scheduler"]["orders"]
        self.assertTrue(orders[0]["available"])
        self.assertEqual(orders[1]["reason"], "capture_failed")

    def test_fields_and_analytic_eligibility_are_distinct(self):
        def collect_pair(changes, units=None):
            def capture(exe, case, params, prior, order, archive):
                counts = counters.parse_csv(self._raw_pair(changes,units),case,prior,order)
                return dict(order=order,counts=counts)
            return self.collect(capture)
        self.assertEqual(len(counters.REQUESTED),33)
        maximum, avg = "smsp__cycles_active.max", "smsp__warps_active.avg"
        result = collect_pair({avg:"N/A"}, {maximum:"warp"})
        self.assertEqual(result["status"], "partial")
        self.assertEqual([r["valid"] for r in result["audit"]], [32,31,32,31])
        self.assertEqual(result["audit"][1]["invalid"], [maximum])
        self.assertEqual(result["audit"][1]["missing"], [avg])
        result = collect_pair({counters.PASSES:2})
        self.assertTrue(result["complete"])
        self.assertFalse(result["single_pass"])
        self.assertEqual(result["status"], "partial")
        result = collect_pair({"sm__ctas_launched_total.sum":32})
        self.assertEqual(result["status"], "ok")
        self.assertIn("CTA",result["quality"][0]["issues"][0])
        cell = result["samples"][0]["counts"]["0"]
        self.assertEqual(cell["metrics"]["smsp__warps_issue_stalled_long_scoreboard_pipe_l1tex.avg"],"7.97")

    def test_profile_no_timing_archive_and_reverse_identity(self):
        def run(order, digest="gpu"):
            rec = dict(self.prior, name="MVT", grid=[16,1], block=[256,1], checks=3,
                       warmup={str(p):None for p in order}, events=[], seed=42001,
                       cubin=digest, original="source", bases={self.case["target"]:4096}, output={"x":"ok"})
            data = "PYK_PROFILE "+json.dumps(rec)+"\n"+self._raw_pair()
            return SimpleNamespace(stdout=data.encode(),returncode=0)
        for digest in ("gpu", "other"):
            with patch.object(counters,"_executable",return_value="ncu"), \
                    patch.object(counters.subprocess,"run",side_effect=[run([0,64]),run([64,0],digest)]) as ncu:
                report = live.profile(self.params)
            self.assertNotIn("measurement", report)
            self.assertNotIn("records", report)
            self.assertEqual(ncu.call_count,2)
            command = ncu.call_args.args[0]
            self.assertNotIn("--set",command)
            self.assertIn("--profile",command)
            self.assertEqual(command[command.index("--metrics")+1].split(","),list(counters.REQUESTED))
            data = report["counters"]
            self.assertEqual(data["status"], "ok" if digest=="gpu" else "partial")
            directory = Path(data["archive"])
            self.assertIsNone(data["archive_error"])
            self.assertEqual(json.loads((directory/"counters.json").read_text(encoding="utf-8")), data)
            for name in ("forward","reverse"):
                self.assertIn("PYK_PROFILE", (directory/(name+".log")).read_text(encoding="utf-8"))
                self.assertIn("smsp__", (directory/(name+".csv")).read_text(encoding="utf-8"))
                self.assertTrue((directory/(name+"-command.json")).exists())
            if digest == "gpu":
                self.assertIn("未比较执行时间", report["layers"][2])
                self.assertNotIn("与计时方向一致", report["layers"][2])

    def test_unavailable_counters_and_failed_archive(self):
        with patch.object(counters,"_executable",side_effect=RuntimeError("no ncu")), \
                patch.object(Path,"mkdir",side_effect=OSError("read only")):
            report = live.profile(self.params)
        data = report["counters"]
        self.assertEqual(data["status"], "unavailable")
        self.assertIn("read only",data["archive_error"])
        self.assertFalse(data["rows"])
        self.assertEqual([a["error"] for a in data["audit"]], ["no ncu"]*4)

    def test_joint_direction_and_disagreement_are_separate(self):
        def capture(exe, case, params, prior, order, archive):
            before = counters.parse_csv(self._raw_pair(), case, prior, order)["0"]
            before.update(dict.fromkeys(counters.METRICS, 100))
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
        del result["samples"][0]["counts"]["0"]["resources"]
        self.assertNotIn("仅支持相关性",counters.explain(static,result,dict(direction="faster"))[2])
        result["single_pass"] = False
        self.assertNotIn("仅支持相关性",counters.explain(static,result,dict(direction="faster"))[2])

    def test_profile_batch_uses_all_defaults_and_keeps_failures(self):
        def fake(values, progress):
            self.assertEqual(list(values), ["preset"])
            if values["preset"] == "BICG":
                raise RuntimeError("no device")
            return dict(counters=dict(status="ok", message="done", rows=[], samples=[]))
        with patch.object(live,"profile",side_effect=fake), patch.object(cli,"_progress"):
            rows = cli._profile_all()
        self.assertEqual([r["preset"] for r in rows], list(cli.presets()))
        self.assertEqual(len(rows), 44)
        self.assertEqual([r["preset"] for r in rows if r["status"] != "ok"], ["BICG"])
        self.assertFalse(any("samples" in r for r in rows))

    def test_profile_batch_rejects_overrides(self):
        with patch.object(cli.sys,"argv",["pyk","profile","--all","--max-pad","0"]), \
                patch.object(cli.sys,"stderr",StringIO()), patch.object(cli,"_profile_all") as collect, \
                self.assertRaises(SystemExit) as error:
            cli.main()
        self.assertEqual(error.exception.code, 2)
        collect.assert_not_called()

    def test_single_layout_has_no_comparison(self):
        self.prior["pad"] = None
        self.case, self.params = prepare({"preset":"nn"})
        data = dict.fromkeys(counters.METRICS,0)
        data.update(metrics=dict.fromkeys(counters.REQUESTED,0),missing=[],invalid=[])
        result = self.collect([dict(order=[0],counts={"0":dict(data, passes=1)})])
        self.assertEqual(result["rows"][0]["baseline"],[0])
        self.assertFalse(result["rows"][0]["candidate"])
        self.assertNotIn("均下降","".join(counters.explain(analyze(self.params),result,{})))
