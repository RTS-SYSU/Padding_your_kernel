"""Check the bundled configurations and all default layouts offline."""
import json
from pathlib import Path
import unittest

from padding_your_kernel.model import analyze, prepare, presets


class ModelTests(unittest.TestCase):
    def test_bundled_configs(self):
        configs = Path(__file__).resolve().parents[1] / "configs"
        self.assertTrue((configs / "mvt.json").is_file())
        for path in configs.glob("*.json"):
            with self.subTest(config=path.name):
                request = json.loads(path.read_bytes())
                self.assertEqual(request["preset"].lower(), path.stem)
                self.assertEqual(prepare(request, live=True)[1], prepare({"preset": request["preset"]})[1])

    def test_all_defaults(self):
        states = []
        nonzero = {}
        no_pitch = {"JACOBI1D","b+tree","bfs","lavaMD","mummergpu","nn"}
        for name, entry in presets().items():
            with self.subTest(name=name):
                data = analyze({"preset":name})
                proof = data["access_proof"]
                states.append(proof["status"])
                self.assertEqual(proof["status"] == "not_applicable", name in no_pitch)
                self.assertEqual(data["pad"] is not None, proof["status"] == "proved")
                self.assertNotIn("pre_run",data)
                self.assertEqual(data["parameters"]["grid"],entry["launches"][0]["grid"])
                self.assertNotIn("measurement",data)
                self.assertNotIn("code",entry)
                self.assertEqual(data["note"], entry["note"])
                self.assertTrue(data["source"])
                self.assertEqual(len(data["source_sha256"]),64)
                self.assertEqual(len(data["layers"]),4)
                self.assertTrue(all(data["layers"]))
                self.assertTrue(data["reason"])
                if data["selection"]:
                    self.assertEqual(data["pad"], data["selection"]["pad"])
                    self.assertTrue(proof["V"]["thread_totals"])
                    self.assertEqual(proof["allowance_bytes"],proof["allowance_lines"]*128)
                    self.assertEqual(proof["all_common_line_windows"],proof["window_delta_upper_B"] == 0)
                    self.assertEqual(len(proof["resource_D"]["selected"]),5)
                    if data["pad"]:
                        self.assertTrue(proof["strict_gain"])
                        nonzero[name] = data["pad"]
                    else:
                        self.assertIsNone(proof["strict_gain"])
        self.assertEqual(nonzero, {
            "2MM": 32, "ADI": 16, "ATAX": 16, "BICG": 16, "CORR": 32, "COVAR": 32,
            "GEMVER": 16, "GESUMMV": 16, "GRAMSCHM": 32, "MVT": 16, "SYRK": 16,
            "SYR2K": 16, "gaussian": 1, "heartwall": 13, "hotspot3D": 32,
            "huffman": 32, "hybridsort": 32, "leukocyte": 32, "lud": 16, "nw": 16,
            "pathfinder": 4, "srad": 32, "streamcluster": 32,
        })
        self.assertEqual([states.count(s) for s in ("proved", "not_applicable")], [38, 6])

    def test_shape_budget_and_launch_all_affect_selection(self):
        for block in (256,512,1024):
            r=analyze(dict(preset="MVT",block=block))
            self.assertEqual(r["pad"], 16)
            self.assertEqual((r["access_proof"]["D0"],r["access_proof"]["D"]), (31,1))
            self.assertEqual(r["stability"]["layouts"][0]["peak_bounds_B"][1], block*4096*4)
        r = analyze(dict(preset="MVT",rows=3264,width=3744,block=544))
        self.assertEqual(r["parameters"]["grid"],[6,1])
        self.assertEqual(analyze(dict(preset="MVT",rows=32,width=39,block=1))["pad"],1)
        self.assertEqual(analyze(dict(preset="MVT",max_pad=0))["pad"],0)
        self.assertEqual(prepare(dict(preset="GEMM",block=[16,16]))[1]["grid"], [32,32])

    def test_reject_incompatible_parameters_before_execution(self):
        for args in ({"code":"test"},{"base":4},{"grid":1},{"block":False},
                     {"max_pad":65},{"width":0},{"rows":2**25},{"grid":[16,2]}):
            with self.assertRaises(ValueError):
                prepare(dict(preset="MVT",**args),live=True)
