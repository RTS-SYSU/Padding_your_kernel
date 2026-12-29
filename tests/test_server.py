"""Exercise the HTTP to job boundary and timing rules without a GPU."""
import http.client
import json
import sys
from threading import Event, Thread
from time import monotonic, sleep
import unittest
from unittest.mock import patch

from padding_your_kernel.live import Jobs, measure as run_measure, run_process, summarize
from padding_your_kernel.model import CATALOG
from padding_your_kernel.server import Server


PROVED = dict(preset="MVT", rows=2, width=7, block=1)


def measure(*args, **kwargs):
    return run_measure(*args, **kwargs, collector=lambda *_: dict(
        status="unavailable", message="offline test", rows=[], samples=[], single_pass=False))


def receipt(params,pad,i,delta=15):
    events = []
    for rev in ([0,1]*4 if pad else []):
        events.append({"order":[pad,0] if rev else [0,pad],
                       "us":{"0":[99,100,101],str(pad):[100-delta]*3}})
    checks = (50 if pad else 1) + int(CATALOG[params["preset"]]["has_reference"])
    return dict(device={"device":"test"},checks=checks,events=events,warmup={"0":99},
                parameters=params,name=params["preset"],grid=params["grid"],block=params["block"],pad=pad,
                seed=42001+i,cubin="test",output={"y":"correct"})


class StartupTests(unittest.TestCase):
    def test_live_port_cannot_be_shared(self):
        with Server(0) as original:
            with self.assertRaises(OSError):
                with Server(original.server_port):
                    self.fail("Two workbenches accepted the same port")

    def test_missing_worker_interpreter(self):
        with patch("padding_your_kernel.live.subprocess.run", side_effect=FileNotFoundError):
            with self.assertRaises(RuntimeError) as failure:
                run_process({}, 0, 0)
        self.assertIn(sys.executable, str(failure.exception))
        self.assertIn("重新启动服务", str(failure.exception))


class TimingTests(unittest.TestCase):
    def test_event_bounds_are_post_selection(self):
        result = measure(PROVED, runner=receipt)
        self.assertEqual(result["measurement"]["direction"], "faster")
        check = result["timing_sensitivity"]
        self.assertEqual(check["all_replacements_direction"], "faster")
        self.assertTrue(check["matches_reported"])
        self.assertEqual(check["processes"][0]["range"], [[85,101],[85,99]])
        baseline = measure(dict(PROVED, max_pad=0), runner=receipt)
        self.assertNotIn("timing_sensitivity", baseline)

    def test_paired_sign_range_without_threshold(self):
        p = dict(preset="MVT",block=[256,1],grid=[16,1])
        for diff, verdict in [(15,"加速"),(-11,"减速"),(10,"加速"),(0.01,"加速"),(-0.01,"减速"),(0,"未定")]:
            result = summarize(64,[receipt(p,64,i,diff) for i in range(3)])
            self.assertEqual((result["rounds"],result["verdict"]), (24,verdict))
        groups = [receipt(p,64,i) for i in range(3)]
        groups[0]["events"][0]["us"]["64"] = [101]*3
        mixed=summarize(64,groups)
        self.assertEqual(mixed["paired_range_us"],[-1,15])
        self.assertEqual(mixed["direction"],"faster")
        self.assertFalse(mixed["all_rounds_same_sign"])
        self.assertEqual(mixed["process_saved_pct"],[15,15,15])
        groups[2] = receipt(p,64,2,0)
        self.assertEqual(summarize(64,groups)["direction"],"unresolved")
        groups[2] = receipt(p,64,2,-2)
        self.assertEqual(summarize(64,groups)["direction"],"unresolved")
        groups[1]["events"][0]["order"] = [64,0]
        with self.assertRaises(ValueError):
            summarize(64,groups)

    def test_zero_and_no_pitch_never_have_speedup(self):
        for stage in ("GEMM","bfs"):
            report = measure({"preset":stage,"max_pad":0},runner=receipt)
            m = report["measurement"]
            self.assertNotIn("pre_run",report)
            self.assertEqual((m["rounds"], m["direction"], m["verdict"], m["speedup"]),
                             (0, None, None, None))

    def test_reject_mismatched_receipt(self):
        for change in ({"pad":0},{"grid":[1,1]},{"checks":2},{"output":{}},{"parameters":{}}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                measure(PROVED, runner=lambda *args: dict(receipt(*args),**change))

    def test_reject_other_column_at_same_launch(self):
        def other_column(params, pad, i):
            return dict(receipt(params, pad, i), parameters=dict(params, k=30))
        with self.assertRaisesRegex(ValueError, "参数"):
            measure(dict(preset="GRAMSCHM", k=31), runner=other_column)


class WebTests(unittest.TestCase):
    def setUp(self):
        self.release = Event()
        def fake(values,progress):
            self.release.wait(8)
            if values["preset"]=="GEMM":
                raise RuntimeError("GPU unavailable")
            return measure(values,progress,runner=receipt)
        def profile(values, progress):
            self.release.wait(8)
            return dict(parameters=values, counters=dict(message="counts only"))
        self.web = Server(0,Jobs(fake, profiler=profile))
        Thread(target=self.web.serve_forever, daemon=True).start()

    def tearDown(self):
        self.release.set()
        self.web.shutdown()
        self.web.server_close()

    def request(self, path, data=None, headers=None):
        client = http.client.HTTPConnection("127.0.0.1", self.web.server_port, timeout=90)
        try:
            if data is None:
                client.request("GET",path)
            else:
                client.request("POST",path,json.dumps(data),headers or {"Content-Type":"application/json"})
            response = client.getresponse()
            raw = response.read()
            return response.status, json.loads(raw) if path.startswith("/api/") else raw.decode()
        finally:
            client.close()

    def finish(self, job):
        self.release.set()
        stop = monotonic()+90
        while job["status"]=="running" and monotonic()<stop:
            sleep(0.05)
            job = self.request("/api/jobs/"+job["id"])[1]
        return job

    def test_accesses_are_static_only(self):
        status, raw = self.request("/api/accesses", dict(preset="MVT", block=512))
        self.assertEqual(status, 200)
        self.assertNotIn("preset", raw)
        code, data = self.request("/api/analyze",raw)
        self.assertEqual(code,200)
        self.assertEqual(data["pad"],16)
        self.assertNotIn("measurement",data)
        self.assertNotIn("candidate_pad",data["access_proof"])
        for mode in ("steps","common","per_map","maps"):
            self.assertEqual(self.request("/api/analyze?mode="+mode,raw)[0],404)
        for path in ("/api/run", "/api/profile", "/api/accesses"):
            self.assertEqual(self.request(path, raw)[0], 400)
        for bad in (dict(raw, max_pad=65), dict(raw, grid=[2**30,1]),
                    dict(raw, preset="MVT"), dict(raw, accesses=[])):
            self.assertEqual(self.request("/api/analyze", bad)[0], 400)
        self.assertEqual(self.request("/api/accesses", dict(preset="nn"))[0], 400)

    def test_configuration_comparison_removed(self):
        self.assertEqual(self.request("/api/launch-audit", [dict(preset="MVT")])[0], 404)
        self.assertEqual(self.request("/comparison.js")[0], 404)
        _, page = self.request("/")
        for removed in ("配置对比", "加入对比", 'data-page="compare"', 'id="run-selected"'):
            self.assertNotIn(removed, page)

    def test_audit_is_a_bounded_static_operation(self):
        target = dict(preset="JACOBI2D", grid=[125,125],block=[8,8])
        code, data=self.request("/api/audit",dict(config=target,pad=56))
        self.assertEqual(code,200)
        self.assertEqual(data["pad"],64)
        x=data["comparisons"]
        self.assertTrue(any(a["pad"]==56 and a["type"]=="role_deficit" for a in x["witnesses"]))
        raw=dict(matrix=dict(rows=2,width=30),grid=[1,1],block=[1,1],
                 accesses=[dict(kind="ld",row=0,col=0)])
        self.assertEqual(self.request("/api/audit",dict(config=raw))[0],200)
        for bad in (dict(config=target,pad=65),dict(config=raw,pad=True),
                    dict(config=target,run=True),dict(config=dict(raw,max_pad=100)),
                    dict(config=dict(preset="nn")),dict(preset="MVT")):
            self.assertEqual(self.request("/api/audit",bad)[0],400)

    def test_no_assumption_or_worker_escape(self):
        for path in ("/api/run","/api/profile"):
            self.assertEqual(self.request(path,{"preset":"MVT","pad":64})[0],400)
        for field in ("capacity_bytes","capacity_kib","selection_conditions","q_bounds","pad"):
            self.assertEqual(self.request("/api/analyze",dict(PROVED,**{field:1}))[0],400)

    def test_quoted_addresses_roundtrip(self):
        raw = dict(matrix=dict(rows=4, width=4, base="0x20000000000004"),
                   accesses=[dict(kind="ld", row="x", col="t", extent=4)],
                   grid=[1,1], block=[4,1])
        status, report = self.request("/api/analyze", raw)
        self.assertEqual(status, 200)
        exported = report["access_input"]
        self.assertEqual(exported["matrix"]["base"], str(2**53+4))
        self.assertEqual(self.request("/api/analyze", exported)[1], report)

    def test_bootstrap_and_boundaries(self):
        _,page = self.request("/")
        self.assertIn("真机验证",page)
        self.assertEqual(page.count('id="run"'),1)
        self.assertNotIn("公式与推导",page)
        self.assertNotIn('id="criteria"',page)
        self.assertIn("硬件计数",page)
        self.assertNotIn("<!-- bootstrap -->",page)
        self.assertNotIn("__global__",page)
        for asset in ("style.css","experiment.css","evidence.css","evidence.js","audit.js","app.js","launch.js","workspace.js","layout.js","observations.js","mark.svg"):
            self.assertEqual(self.request("/"+asset)[0],200)
        self.assertEqual(len(self.request("/api/presets")[1]["presets"]),44)
        self.assertEqual(self.request("/api/analyze",{"preset":"MVT"})[1]["pad"],16)
        self.assertIn('id="download-analysis"',page)
        self.assertNotIn("事前判断",page)
        self.assertNotIn('id="prior-verdict"',page)
        self.assertIn('id="pad-speedup"',page)
        status,info = self.request("/api/analyze",dict(PROVED,
            conditions=dict(translation=dict(window_bytes=4096))))
        self.assertEqual(status,200)
        tr, = info["four_layers"]["service"]["translations"]
        self.assertEqual(tr["baseline"]["P_K"],1)
        self.assertIsNone(tr["candidate"]["misses"])
        self.assertNotIn("pre_run",info)
        self.assertEqual(self.request("/api/run",dict(preset="MVT",conditions={"code":"xxx"}))[0],400)
        self.assertEqual(self.request("/api/run",{"preset":"MVT","code":"xxx"})[0],400)
        self.assertEqual(self.request("/api/run",{"preset":"MVT"},{"Origin":"http://example.com"})[0],403)
        self.assertEqual(self.request("/api/run",{"preset":"MVT"},{"Content-Type":"text/plain"})[0],415)

    def test_pad_zero_has_no_direction(self):
        status, report = self.request("/api/analyze", {"preset": "3DCONV"})
        self.assertEqual(status, 200)
        self.assertEqual(report["pad"], 0)
        self.assertNotIn("pre_run",report)
        self.assertEqual(report["four_layers"]["reason"], "same_layout")
        self.assertNotIn("未定", "".join(report["layers"]))

    def test_custom_operations_through_job_boundary(self):
        inputs = dict(preset="3DCONV", slice=254, block=[16, 12])
        status, job = self.request("/api/run", inputs)
        self.assertEqual(status, 202)
        self.assertEqual(job["parameters"]["grid"], [16, 22])
        result = self.finish(job)["result"]
        self.assertEqual(result["parameters"]["slice"], 254)
        self.assertEqual(result["pad"], 32)
        self.assertTrue(all(rec["parameters"] == result["parameters"] for rec in result["records"]))
        for invalid in (dict(inputs, slice=255), dict(inputs, grid=[15, 22]),
                        dict(preset="GRAMSCHM", k=2048), dict(preset="srad", width=2001)):
            for endpoint in ("/api/analyze", "/api/accesses", "/api/profile", "/api/run"):
                self.assertEqual(self.request(endpoint, invalid)[0], 400)

    def test_profile_endpoint_uses_same_queue_without_timing(self):
        self.assertIn('id="profile"',self.request("/")[1])
        self.assertEqual(self.request("/api/profile",dict(preset="MVT",path="unsafe"))[0],400)
        status,job = self.request("/api/profile",PROVED)
        self.assertEqual(status,202)
        self.assertEqual(self.request("/api/run",PROVED)[0],409)
        report = self.finish(job)["result"]
        self.assertNotIn("measurement",report)
        self.assertEqual(report["counters"]["message"],"counts only")

    def test_single_flight(self):
        status,job = self.request("/api/run",PROVED)
        self.assertEqual(status,202)
        self.assertEqual(self.request("/api/run",PROVED)[0],409)
        report = self.finish(job)["result"]
        self.assertEqual(report["parameters"]["grid"],[2,1])
        self.assertEqual(report["pad"],1)
        self.assertEqual(report["measurement"]["verdict"],"加速")
        self.assertNotIn("pre_run",report)
        _, static = self.request("/api/analyze",report["parameters"])
        self.assertEqual(report["selection"], static["selection"])
        self.assertEqual(report["counters"]["status"],"unavailable")
        self.assertEqual(len(report["layers"]),4)

    def test_failure_is_not_a_measurement(self):
        job = self.finish(self.request("/api/run",{"preset":"GEMM","max_pad":0})[1])
        self.assertEqual((job["status"], job["message"]),("error","GPU unavailable"))
        self.assertNotIn("result",job)
