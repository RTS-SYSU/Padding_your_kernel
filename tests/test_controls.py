"""Static controls are downstream of the full decision. No speed labels are used."""

from copy import deepcopy
from itertools import product
from unittest import TestCase
import json
from pathlib import Path

from padding_your_kernel.expression import audit, calculate


class Controls(TestCase):
    def test_launch_only_changes_warp_pairs(self):
        folder = Path(__file__).resolve().parents[1] / "configs/expressions"
        a, b = (
            json.loads((folder / f"two-rows-{name}.json").read_bytes())
            for name in ("wide", "tall")
        )
        self.assertEqual(dict(a, block=b["block"], grid=b["grid"]), b)
        for d, width in product((2, 4), (128, 256, 384)):
            for cfg, expected in ((a, 32 // d), (b, 32)):
                sample = deepcopy(cfg)
                sample["matrix"].update(width=width, rows=d + 2)
                sample["accesses"][0]["row"] = f"{d}*(x//16)+y"
                r = audit(sample, [1, 32, 64, 1])
                choices = r.pop("comparisons")
                self.assertEqual(calculate(sample), r)
                self.assertEqual(r["pad"], expected)
                self.assertEqual(r["access_proof"]["reasons"], ["D"])
                self.assertEqual(choices["rules"]["odd_lines"], 32)
                controls = {z["pad"]: z for z in choices["rows"]}
                self.assertEqual(len(controls), len(choices["rows"]))
                self.assertEqual(controls[32]["strict_D_candidate"], cfg == b or d == 2)
                self.assertEqual(controls[expected]["D"]["slice_mod"], 0)
                self.assertEqual(controls[0]["D"]["slice_mod"], 1)
                self.assertTrue(
                    all(t["six"] == [0, 8, 0, 64, 0, 4] for t in r["fixed_geometry"])
                )

    def test_bytes_budget_and_invalid_requests(self):
        cfg = dict(
            matrix=dict(rows=2, width=5, element_bytes=8),
            block=[2, 1],
            grid=[1, 1],
            accesses=[dict(kind="ld", row="x", col=0)],
            max_pad=3,
            sector_bytes=16,
            line_bytes=64,
        )
        controls = audit(cfg)["comparisons"]
        self.assertEqual(controls["rules"]["odd_lines"], 3)
        self.assertEqual(controls["rules"]["sector_aligned"], 1)
        self.assertEqual(controls["outside_limit"], dict(one_line=8))
        self.assertEqual(controls["rows"][-1]["extra_storage_bytes"], 48)
        for v in ([-1], [4], [True], [1.5], 0, None):
            with self.assertRaises(ValueError):
                audit(cfg, v)
        self.assertEqual(len(audit(dict(cfg, max_pad=0))["comparisons"]["rows"]), 1)

    def test_forced_zero_with_multiple_certificates(self):
        cfg = dict(
            matrix=dict(rows=512, width=2, element_bytes=8),
            block=[2, 32],
            grid=[8, 1],
            accesses=[
                dict(kind=k, row="64*bx+4*(ty//2)+2*t+ty%2", col="tx", extent=2)
                for k in ("ld", "st")
            ],
        )
        d = audit(cfg)
        self.assertEqual(d["pad"], 0)
        p = next(row for row in d["comparisons"]["rows"] if "odd_lines" in row["rules"])
        self.assertEqual(p["first"], "V")
        self.assertGreater(
            p["V"]["candidate_warp_lines_lower"], p["V"]["baseline_warp_lines"]
        )
        self.assertFalse(p["Q0"]["allowed"])
        self.assertGreater(p["Q0"]["cardinality"]["witness_delta"], 0)

    def test_position_choice_can_fail_zero_allowance(self):
        cfg = dict(
            matrix=dict(rows=32, width=1024),
            block=[32, 1],
            grid=[1, 1],
            accesses=[dict(kind="ld", row="x", col="t", extent=1024)],
        )
        got = audit(cfg)
        cmp = got.pop("comparisons")
        self.assertEqual(got, calculate(cfg))
        self.assertIn("position", got["access_proof"]["reasons"])
        chosen = next(z for z in cmp["rows"] if "selected" in z["rules"])
        self.assertFalse(chosen["Q0"]["allowed"])
        self.assertGreater(cmp["selected"]["allowance_lines"], 0)
