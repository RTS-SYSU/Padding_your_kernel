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
        positive = dict(ADI=64, ATAX=64, BICG=64, GEMVER=64, GESUMMV=64, GRAMSCHM=64,
                        JACOBI2D=24, MVT=64, SYR2K=64, SYRK=64, hotspot=10, huffman=64,
                        kmeans=30, leukocyte=15, particlefilter=3, pathfinder=20, srad=64)
        no_pitch = {"JACOBI1D","b+tree","bfs","lavaMD","mummergpu","nn"}
        for name, entry in presets().items():
            with self.subTest(name=name):
                data = analyze({"preset":name})
                self.assertEqual(data["pad"], None if name in no_pitch else positive.get(name,0))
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
                    v = data["selection"]
                    self.assertTrue(all(v["selected"][k] <= b for k,b in v["baseline"].items()))
                    if data["pad"] and not v["improved"]:
                        self.assertLess(v["min_excess"],data["d0"])

    def test_shape_budget_and_launch_all_affect_selection(self):
        self.assertEqual(analyze(dict(preset="MVT",block=1024))["pad"],56)
        self.assertEqual(analyze(dict(preset="mvt",rows=3584,width=3520,block=512))["pad"],24)
        r = analyze(dict(preset="MVT",rows=3264,width=3744,block=544))
        self.assertEqual((r["parameters"]["grid"], r["pad"]), ([6,1],40))
        self.assertEqual(analyze(dict(preset="MVT",max_pad=0))["pad"],0)
        self.assertEqual(prepare(dict(preset="GEMM",block=[16,16]))[1]["grid"], [32,32])

    def test_reject_incompatible_parameters_before_execution(self):
        for args in ({"code":"test"},{"base":4},{"grid":1},{"block":False},
                     {"max_pad":65},{"width":0},{"rows":2**25},{"grid":[16,2]}):
            with self.assertRaises(ValueError):
                prepare(dict(preset="MVT",**args),live=True)
