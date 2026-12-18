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
                name=params["preset"],grid=params["grid"],block=params["block"],pad=pad,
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
    def test_all_verdicts_and_threshold(self):
        p = dict(preset="MVT",block=[256,1],grid=[16,1])
        for diff, verdict in [(15,"加速"),(-11,"减速"),(10,"未定"),(0,"未定")]:
            result = summarize(64,[receipt(p,64,i,diff) for i in range(3)])
            self.assertEqual((result["rounds"],result["verdict"]), (24,verdict))
        groups = [receipt(p,64,i) for i in range(3)]
        groups[1]["events"][0]["order"] = [64,0]
        with self.assertRaises(ValueError):
            summarize(64,groups)

    def test_zero_and_no_pitch_never_have_speedup(self):
        for stage in ("GEMM","bfs"):
            report = measure({"preset":stage},runner=receipt)
            m = report["measurement"]
            self.assertIsNone(report["pre_run"])
            self.assertEqual((m["rounds"], m["direction"], m["verdict"], m["speedup"]),
                             (0, None, None, None))

    def test_reject_mismatched_receipt(self):
        for change in ({"pad":0},{"grid":[1,1]},{"checks":2},{"output":{}}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                measure({"preset":"MVT"}, runner=lambda *args: dict(receipt(*args),**change))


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
        client = http.client.HTTPConnection("127.0.0.1", self.web.server_port, timeout=12)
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
        stop = monotonic()+10
        while job["status"]=="running" and monotonic()<stop:
            sleep(0.05)
            job = self.request("/api/jobs/"+job["id"])[1]
        return job

    def test_bootstrap_and_boundaries(self):
        _,page = self.request("/")
        self.assertIn("启动真机实验",page)
        self.assertNotIn("公式与推导",page)
        self.assertNotIn('id="criteria"',page)
        self.assertIn("硬件计数",page)
        self.assertNotIn("<!-- bootstrap -->",page)
        self.assertNotIn("__global__",page)
        for asset in ("style.css","experiment.css","app.js","mark.svg"):
            self.assertEqual(self.request("/"+asset)[0],200)
        self.assertEqual(len(self.request("/api/presets")[1]["presets"]),44)
        self.assertEqual(self.request("/api/analyze",{"preset":"MVT"})[1]["pad"],64)
        self.assertIn('id="download-analysis"',page)
        self.assertIn("事前判断",page)
        self.assertIn('id="prior-verdict"',page)
        self.assertIn('id="pad-speedup"',page)
        status,info = self.request("/api/analyze",dict(preset="MVT",rows=512,width=512,
            conditions=dict(translation=dict(window_bytes=4096))))
        self.assertEqual(status,200)
        tr, = info["four_layers"]["service"]["translations"]
        self.assertEqual(tr["baseline"]["P_K"],256)
        self.assertIsNone(tr["candidate"]["misses"])
        self.assertEqual(info["pre_run"]["verdict"], "未定")
        self.assertNotIn("translation_misses", info["pre_run"]["delta"])
        self.assertEqual(self.request("/api/run",dict(preset="MVT",conditions={"code":"xxx"}))[0],400)
        self.assertEqual(self.request("/api/run",{"preset":"MVT","code":"xxx"})[0],400)
        self.assertEqual(self.request("/api/run",{"preset":"MVT"},{"Origin":"http://example.com"})[0],403)
        self.assertEqual(self.request("/api/run",{"preset":"MVT"},{"Content-Type":"text/plain"})[0],415)

    def test_pad_zero_has_no_direction(self):
        status, report = self.request("/api/analyze", {"preset": "3DCONV"})
        self.assertEqual(status, 200)
        self.assertEqual(report["pad"], 0)
        self.assertIsNone(report["pre_run"])
        self.assertEqual(report["four_layers"]["reason"], "same_layout")
        self.assertNotIn("未定", "".join(report["layers"]))

    def test_profile_endpoint_uses_same_queue_without_timing(self):
        self.assertIn('id="profile"',self.request("/")[1])
        self.assertEqual(self.request("/api/profile",dict(preset="MVT",path="unsafe"))[0],400)
        status,job = self.request("/api/profile",dict(preset="MVT"))
        self.assertEqual(status,202)
        self.assertEqual(self.request("/api/run",dict(preset="MVT"))[0],409)
        report = self.finish(job)["result"]
        self.assertNotIn("measurement",report)
        self.assertEqual(report["counters"]["message"],"counts only")

    def test_single_flight(self):
        status,job = self.request("/api/run",dict(preset="MVT", block=512, rows=3584, width=3520))
        self.assertEqual(status,202)
        self.assertEqual(self.request("/api/run",{"preset":"MVT"})[0],409)
        report = self.finish(job)["result"]
        self.assertEqual(report["parameters"]["grid"],[7,1])
        self.assertEqual(report["pad"],24)
        self.assertEqual(report["measurement"]["verdict"],"加速")
        self.assertEqual(report["pre_run"]["verdict"], "未定")
        _, static = self.request("/api/analyze",report["parameters"])
        self.assertEqual(report["pre_run"], static["pre_run"])
        self.assertEqual(report["counters"]["status"],"unavailable")
        self.assertEqual(len(report["layers"]),4)

    def test_failure_is_not_a_measurement(self):
        job = self.finish(self.request("/api/run",{"preset":"GEMM"})[1])
        self.assertEqual((job["status"], job["message"]),("error","GPU unavailable"))
        self.assertNotIn("result",job)
