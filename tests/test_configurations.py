"""Static checks of the editor contract and the execution adapter. No CUDA required."""
import json
from io import StringIO
import sys
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from padding_your_kernel import worker
from padding_your_kernel.launches import load_cases, with_sources
from padding_your_kernel.model import analyze, export_accesses, prepare, presets


class Configurations(TestCase):
    def configured(self, **request):
        case, parameters = prepare(request)
        self.assertEqual(prepare(json.loads(json.dumps(parameters)), live=True), (case, parameters))
        return case, parameters

    def test_editor_policy_and_immutable_originals(self):
        catalog = load_cases()
        info = presets()
        self.assertEqual(len(info), 44)
        self.assertEqual(sum(len(item["launches"]) for item in info.values()), 180)
        self.assertEqual(sum(item["resizable"] for item in info.values()), 7)
        self.assertEqual(sum(item["custom_launch"] for item in info.values()), 26)
        for axes, expected in [(0, 18), (1, 15), (2, 11)]:
            self.assertEqual(sum(item["policy"]["axes"] == axes for item in info.values()), expected)
        for name, item in info.items():
            self.assertTrue(item["reason"])
            for launch in item["launches"]:
                case, _ = self.configured(preset=name, **launch)
                self.assertEqual(case["block"], launch["block"])
                self.assertEqual(case["grid"], launch["grid"])
            self.assertEqual(prepare(dict(preset=name))[0], dict(catalog[name], base=0))
        self.assertEqual(catalog, load_cases())

    def test_custom_2d_coverage_uses_execution_domain(self):
        names = {"2DCONV", "2MM", "3DCONV", "3MM", "DOITGEN", "FDTD-2D",
                 "GEMM", "JACOBI2D", "SYRK", "SYR2K"}
        for name in names:
            with self.subTest(name=name):
                case, params = self.configured(preset=name, block=[24, 8])
                _, nx, _, ny = case["domain"]
                gx, gy = (nx + 23) // 24, (ny + 7) // 8
                self.assertEqual(params["grid"], [gx, gy])
                self.configured(**dict(params, grid=[gx + 1, gy + 1]))
                for grid in ([gx - 1, gy], [gx, gy - 1]):
                    with self.assertRaises(ValueError):
                        prepare(dict(params, grid=grid))
        # The end coordinates of the active rectangle are exclusive.
        case, params = self.configured(preset="3DCONV", block=[15, 15])
        self.assertEqual(params["grid"], [17, 17])
        self.assertEqual(case["shape"], [65536, 256])
        self.assertEqual(prepare(dict(preset="kmeans"))[1]["grid"], [1936, 1])
        self.assertEqual(prepare(dict(preset="kmeans", grid=1930))[1]["grid"], [1930, 1])

    def test_unguarded_blocks_must_cover_exactly(self):
        for name, block, grid in (("cfd", [96, 1], [1012, 1]), ("huffman", [8, 1], [128, 1]),
                                  ("hybridsort", [16, 1], [64, 1]), ("hotspot3D", [8, 32], [64, 16])):
            with self.subTest(name=name):
                c, p = self.configured(preset=name, block=block)
                self.assertEqual(c["grid"], grid)
                with self.assertRaises(ValueError):
                    prepare(dict(p, grid=[grid[0]+1, grid[1]]))
                with self.assertRaises(ValueError):
                    prepare(dict(preset=name, block=[17, block[1]]))

    def test_unverified_modes_and_bad_positions(self):
        for name, opts in (
            ("GEMM", dict(block=[32, 33])), ("GEMM", dict(block=[2, 2], grid=[256, 65536])),
            ("GEMM", dict(grid=[2000000, 64])), ("GEMM", dict(k=0)),
            ("GRAMSCHM", dict(slice=1)), ("GRAMSCHM", dict(k=2048)),
            ("GRAMSCHM", dict(k=-1)), ("GRAMSCHM", dict(k=True)),
            ("GRAMSCHM", dict(k=None)), ("GRAMSCHM", dict(rows=1024, width=2048)),
            ("GRAMSCHM", dict(rows=4096, width=2000, k=2000)),
            ("3DCONV", dict(slice=255)), ("3DCONV", dict(slice=0)),
            ("3DCONV", dict(k=1, slice=1)), ("3DCONV", dict(slice=1.3)),
            ("srad", dict(width=4112)), ("srad", dict(width=2010)),
            ("srad", dict(rows=16)), ("srad", dict(width=16)),
            ("srad", dict(block=[8, 32])), ("srad", dict(width=2000, grid=[128, 128])),
            ("SYR2K", dict(block=[17, 24])), ("pathfinder", dict(grid=500)),
            ("bfs", dict(block=128)), ("kmeans", dict(grid=1929)),
        ):
            with self.subTest(name=name, opts=opts), self.assertRaises(ValueError):
                prepare(dict(preset=name, **opts), live=True)

    def test_gramschm_changes_column_and_both_kernel_headers(self):
        c, p = self.configured(preset="GRAMSCHM", rows=4096, width=2000, k=31, block=256)
        self.assertEqual(p["k"], 31)
        self.assertEqual(c["args"], [4096, 2000, "a", "r", "q", 31])
        self.assertEqual(c["buffers"], dict(a=[4096, 2000], q=8192000, r=4000000))
        self.assertEqual(export_accesses(p)["accesses"][0]["col"], 31)
        stub = '#define NI 1\n#define _PB_NI 1\n#define NJ 1\n#define _PB_NJ 1\nextern "C" void f(){}'
        with patch("padding_your_kernel.datasets.extract", return_value=dict(code=stub, reference=stub)):
            adjusted = with_sources(c)
        for key in ("code", "reference"):
            self.assertIn("#define NI 4096\n#define _PB_NI 4096", adjusted[key])
            self.assertIn("#define NJ 2000\n#define _PB_NJ 2000", adjusted[key])

    def test_srad_nonsquare_shape_and_fixed_tile(self):
        c, p = self.configured(preset="srad", rows=2032, width=2000)
        self.assertEqual(p["grid"], [125, 127])
        self.assertEqual(c["domain"], [0, 2000, 0, 2032])
        self.assertEqual(c["args"][-3:-1], [2000, 2032])
        for key, size in c["buffers"].items():
            self.assertEqual(size, [2032, 2000] if key == c["target"] else 2000 * 2032)
        with patch("padding_your_kernel.datasets.extract", return_value=dict(code="a", reference="b")):
            self.assertEqual(with_sources(c)["reference"], "b")

    def test_slice_argument_and_row_shift_agree(self):
        c, p = self.configured(preset="3DCONV", slice=254, block=[16, 12])
        self.assertEqual(p["grid"], [16, 22])
        self.assertEqual(c["args"][-1], 254)
        self.assertEqual(export_accesses(p)["accesses"][0]["dr"], 254 * 256)
        self.assertEqual(prepare(dict(preset="3DCONV"))[0]["args"][-1], 1)

    def test_worker_rechecks_stage_and_echoes_exact_configuration(self):
        c, p = self.configured(preset="GRAMSCHM", k=31)
        def trial(case, pad, index, order):
            self.assertEqual((case, pad, index, order), (c, 32, 0, None))
            return dict(pad=pad)

        device = SimpleNamespace(trial=trial)
        for pad in (31, 32):
            stdin = StringIO(json.dumps(dict(parameters=p, pad=pad, index=0)))
            with patch.object(sys, "argv", ["worker"]), patch.object(sys, "stdin", stdin), \
                    patch.object(sys, "stdout", StringIO()) as stdout, \
                    patch.dict(sys.modules, {"padding_your_kernel.device": device}), \
                    patch("padding_your_kernel.launches.with_sources", side_effect=lambda x: x):
                if pad == 32:
                    worker.main()
                    self.assertEqual(json.loads(stdout.getvalue())["parameters"], p)
                else:
                    with self.assertRaisesRegex(ValueError, "选值结果不符"):
                        worker.main()

    def test_proofs_replay_without_preset_or_source(self):
        for q, expected in [
            (dict(preset="3DCONV", block=[32, 8]), 0),
            (dict(preset="3DCONV", block=[16, 16]), 32),
            (dict(preset="3DCONV", block=[16, 12], slice=254), 32),
            (dict(preset="GRAMSCHM", k=31), 32),
            (dict(preset="GRAMSCHM", rows=4096, width=2000, k=31), 15),
            (dict(preset="srad", rows=2032, width=2000), 0),
            (dict(preset="srad", rows=2032, width=2032), 48),
        ]:
            with self.subTest(q=q):
                data = analyze(q)
                plain = analyze(export_accesses(q))
                self.assertEqual(data["pad"], expected)
                self.assertEqual(data["access_proof"], plain["access_proof"])
                self.assertEqual(data["fixed_geometry"], plain["fixed_geometry"])
                self.assertNotIn("measurement", data)
                self.assertNotIn("pre_run", data)
