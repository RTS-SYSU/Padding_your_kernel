"""Exercise the public static boundary and optional post-run evidence on CPU."""

from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
import subprocess
import sys
from unittest import TestCase
from unittest.mock import patch

from padding_your_kernel import cli, live, model
from padding_your_kernel.layers import evidence_report


ROOT = Path(__file__).resolve().parents[1]


class AccessAPI(TestCase):
    def test_only_coordinates_needed_in_a_fresh_interpreter(self):
        # -S drops every third-party dependency, including numpy.
        code = """
import sys
def guard(event, args):
    if event == 'open' and str(args[0]).lower().endswith(('catalog.json', 'instructions.json')):
        raise AssertionError(args[0])
    if event in ('subprocess.Popen', 'os.system'):
        raise AssertionError(event)
sys.addaudithook(guard)
sys.path.insert(0, sys.argv.pop(1))
from padding_your_kernel.cli import main
main()
"""
        raw = (ROOT / "configs/expressions/row.json").read_bytes()
        cmd = [
            sys.executable,
            "-I",
            "-S",
            "-B",
            "-X",
            "utf8",
            "-c",
            code,
            str(ROOT / "src"),
            "analyze",
            "--config",
            "-",
        ]
        for flags, expected in (([], 16),):
            data = json.loads(subprocess.check_output(cmd + flags, input=b"\xef\xbb\xbf" + raw))
            self.assertEqual(data["pad"], expected)
            self.assertNotIn("kernel", data)
            self.assertNotIn("four_layers", data)
            self.assertNotIn("measurement", data)

    def test_export_roundtrip_and_raw_input_is_static_only(self):
        config = dict(preset="MVT", block=512)
        buf = StringIO()
        with (
            patch.object(sys, "argv", ["pyk", "analyze", "MVT", "--block", "512", "--export-accesses"]),
            redirect_stdout(buf),
        ):
            cli.main()
            selected = model.analyze(config)
        raw = json.loads(buf.getvalue())
        self.assertFalse(set(raw) & {"preset", "kernel", "order", "instructions", "pad", "keep", "selection_conditions", "capacity_bytes"})
        self.assertEqual(raw, selected["access_input"])
        with patch.object(model, "_catalog", side_effect=AssertionError):
            replay = model.analyze(raw)
            for k in ("pad", "selection", "stability", "access_proof"):
                self.assertEqual(replay[k], selected[k])
            for fn in (live.measure, live.profile):
                with self.assertRaisesRegex(ValueError, "静态"):
                    fn(raw)
        with self.assertRaises(ValueError):
            model.analyze(dict(raw, preset="MVT"))
        with self.assertRaises(ValueError):
            model.export_accesses(dict(preset="nn"))
        self.assertEqual(model.analyze(dict(preset="nn"))["access_proof"]["status"], "not_applicable")

    def test_removed_switches_and_explicit_values_are_rejected(self):
        for flag in (["--declare-steps"],["--capacity-kib","89"],["--capacity-bytes","1024"],
                     ["--no-instructions"]):
            with patch.object(sys,"argv",["pyk","analyze","MVT",*flag]), \
                    redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                cli.main()
        for field in ("capacity_kib","capacity_bytes","pad","selection_conditions"):
            with self.assertRaises(ValueError):
                model.analyze({"preset":"MVT",field:1})
        with self.assertRaises(ValueError):
            model.analyze(dict(preset="MVT",conditions={"instruction_evidence":True}))

    def test_missing_proof_does_not_start_a_worker(self):
        report = dict(pad=32, access_proof=dict(status="not_applicable"))
        with patch.object(live, "analyze", return_value=report):
            for fn in (live.measure, live.profile):
                with self.assertRaisesRegex(ValueError, "未启动"):
                    fn(dict(preset="MVT"), collector=lambda *a, **k: self.fail("collector"))

    def test_invalid_candidate_cannot_reach_a_collector(self):
        config=dict(preset="MVT",pad=64)
        runner = lambda *a,**k: self.fail("unexpected device call")
        with self.assertRaises(ValueError):
            live.measure(config,runner=runner,collector=runner)
        with self.assertRaises(ValueError):
            live.profile(config,collector=runner)
        jobs=live.Jobs(runner,profiler=runner)
        self.addCleanup(jobs.close)
        for profile_only in (False,True):
            with self.assertRaises(ValueError):
                jobs.start(config,profile_only=profile_only)

    def test_prior_response_cannot_rewrite_fresh_calculations(self):
        config=dict(preset="MVT",rows=2,width=7,block=1)
        case,_=model.prepare(config)
        first=model.analyze(config)
        after=evidence_report(case,first,{},[dict(cubin="live")])
        self.assertEqual(first["selection"],after["selection"])
        self.assertNotIn("instruction_evidence",after)
        self.assertNotIn("timing_image",first)
        first["pad"]=63
        first["access_proof"]["primary_pad"]=63
        self.assertEqual(model.analyze(config)["pad"],1)
        self.assertEqual(model.analyze(config)["access_proof"]["primary_pad"],1)
        with self.assertRaises(ValueError):
            evidence_report(case,first,{},[dict(cubin="live"), dict(cubin="other")])

    def test_worker_rechecks_proof_before_opening_any_source_or_driver(self):
        from padding_your_kernel import worker
        for config,pad in ((dict(preset="MVT"),64), (dict(preset="MVT"),0),
                           (dict(preset="MVT",width=40,rows=2,block=1),1)):
            payload = dict(parameters=config,pad=pad,index=0)
            with patch.object(sys,"argv",["worker"]), patch.object(sys,"stdin",StringIO(json.dumps(payload))), \
                    patch("padding_your_kernel.launches.with_sources",side_effect=AssertionError), \
                    self.assertRaisesRegex(ValueError,"选值结果"):
                worker.main()
