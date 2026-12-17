"""No CUDA imports: verify only launch bounds and trusted shape substitution."""
import unittest

from padding_your_kernel.launches import configure, describe, load_cases


class LaunchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases = load_cases()

    def test_catalog_and_presets_round_trip(self):
        self.assertEqual(len(self.cases), 44)
        self.assertEqual(sum(c["target"] is None for c in self.cases.values()), 6)
        self.assertEqual(sum(len(describe(c)["launches"]) for c in self.cases.values()), 180)
        for name, case in self.cases.items():
            with self.subTest(name=name):
                presets = describe(case)["launches"]
                self.assertEqual(presets[0], dict(block=case["block"], grid=case["grid"]))
                self.assertEqual(configure(case), case)
                for preset in presets:
                    chosen = configure(case, **preset)
                    self.assertEqual(chosen["block"], preset["block"])
                    self.assertEqual(chosen["grid"], preset["grid"])
                    bx, by = chosen["block"]
                    gx, gy = chosen["grid"]
                    self.assertLessEqual(bx * by, 1024)
                    if case.get("domain"):
                        self.assertGreaterEqual(bx * gx, case["domain"][1])
                        self.assertGreaterEqual(by * gy, case["domain"][3])
                    if name in {"cfd", "huffman", "hybridsort", "hotspot3D"}:
                        self.assertEqual(case["domain"], [0, bx * gx, 0, by * gy])

    def test_rectangular_row_reductions(self):
        for name, vector in {"MVT":"vy", "ATAX":"vx", "BICG":"vp",
                             "GEMVER":"vx", "GESUMMV":"vx"}.items():
            with self.subTest(name=name):
                case = self.cases[name]
                presets = describe(case)["launches"]
                for block in (256, 512, 1024):
                    self.assertIn(dict(block=[block,1], grid=[4096//block,1]), presets)
                c = configure(case, 1057, 67, [544, 1])
                self.assertEqual(c["grid"], [2, 1])
                self.assertEqual(c["domain"], [0, 1057, 0, 1])
                self.assertEqual(c["shape"], [1057, 67])
                self.assertEqual(c["ops"], [[67, ["ld", "x", "t"]]])
                self.assertEqual(c["buffers"][c["target"]], c["shape"])
                self.assertEqual(c["buffers"][vector], 67)
                for output in c["outputs"]:
                    self.assertEqual(c["buffers"][output], 1057)
                self.assertNotIn("code", c)
                self.assertNotIn("reference", c)
                self.assertTrue(c["has_reference"])
                self.assertEqual(case["shape"], [4096, 4096])
        c = configure(self.cases["BICG"], 67, 1057)
        self.assertEqual(c["args"][:2], [67, 1057])

    def test_tile_extents_and_edges(self):
        for name, grid in (("JACOBI2D", [63, 63]), ("3DCONV", [16, 16]),
                           ("GEMM", [32, 32])):
            c = configure(self.cases[name], block=[16, 16])
            self.assertEqual(c["grid"], grid)
        self.assertEqual(configure(self.cases["kmeans"])["grid"], [1936, 1])

    def test_invalid_or_unverified_combinations_rejected(self):
        for name, args in (
            ("MVT", dict(block=[256,1], grid=[15,1])),
            ("MVT", dict(block=[128,2])),
            ("MVT", dict(block=[True,1])),
            ("MVT", dict(grid=[2**32,1])),
            ("MVT", dict(rows=0)),
            ("MVT", dict(width="1024")),
            ("MVT", dict(rows=8192, width=8192)),
            ("MVT", dict(rows=8193, width=100)),
            ("cfd", dict(block=[512,1])),   # tid is unguarded
            ("hotspot3D", dict(block=[16,16], grid=[33,32])),
            ("SYRK", dict(block=[32,16])),
            ("GEMM", dict(rows=513)),
            ("pathfinder", dict(block=[128,1])),
            ("bfs", dict(rows=12)),
        ):
            with self.subTest(name=name, args=args), self.assertRaises(ValueError):
                configure(self.cases[name], **args)
        with self.assertRaises(ValueError):
            configure({"name":"arbitrary"})

    def test_never_uses_supplied_kernel_text_or_buffers(self):
        c = load_cases()["MVT"]
        c.update(code="injected", reference="injected", buffers={})
        self.assertEqual(configure(c), self.cases["MVT"])
