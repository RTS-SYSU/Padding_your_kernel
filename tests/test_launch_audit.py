"""Independent coordinate and finite-domain checks for multi-launch comparisons."""

from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
from itertools import product
import json
from pathlib import Path
import sys
from unittest import TestCase
from unittest.mock import patch

from padding_your_kernel import cli
from padding_your_kernel.launch_audit import _common, compare


def inputs():
    root = Path(__file__).resolve().parents[1] / "configs/expressions"
    return [root / f"two-rows-{name}.json" for name in ("wide", "tall")]


def same_structure(p):
    # Directly list the 64 word addresses under each partition.
    # At V's lower bound each warp has four sectors and two lines.
    # Odd line separation is necessary for zero binary excess. It also
    # yields distinct modulo-4 and modulo-256 residues. For any two such
    # lines each XOR envelope remains one under independent phases.
    addr = {
        (x, y): (4 * (x // 16) + y) * (128 + p) + x % 16
        for x in range(32)
        for y in range(2)
    }
    for dim, i in product((0, 1), (0, 1)):
        warp = {a for (x, y), a in addr.items() if (x // 16, y)[dim] == i}
        lines = sorted({a // 32 for a in warp})
        if (
            len({a // 8 for a in warp}) != 4
            or len(lines) != 2
            or not (lines[1] - lines[0]) % 2
        ):
            return False
    return True


class LaunchAuditTests(TestCase):
    def setUp(self):
        self.maps = [json.loads(p.read_bytes()) for p in inputs()]

    def test_joint_properties_are_stronger_than_relaxing_the_last_tie(self):
        original = deepcopy(self.maps)
        report = compare(self.maps)
        self.assertEqual(self.maps, original)
        self.assertFalse(report["selection_affected"])
        self.assertEqual([r["pad"] for r in report["launches"]], [8, 32])
        self.assertEqual(
            report["decisions"], dict(common=[], minimum_conflicts=1, conflict=[0, 1])
        )
        self.assertEqual(report["before_integer"]["common"], [40, 48])
        proof = report["tied_V_Q0_and_selected_D"]
        self.assertEqual(proof["common"], [40])
        self.assertEqual(proof["common"], [p for p in range(65) if same_structure(p)])
        blocked = [r for r in proof["checks"] if r["pad"] == 48 and r["failed"]]
        self.assertEqual(len(blocked), 1)
        self.assertEqual(blocked[0]["D_increases"], {"binary": [0, 1]})

    def test_lower_common_storage_limit_and_cli(self):
        with (
            patch.object(
                sys, "argv", ["pyk", "launch-audit", "--configs", *map(str, inputs())]
            ),
            redirect_stdout(StringIO()) as out,
        ):
            cli.main()
        self.assertEqual(json.loads(out.getvalue()), compare(self.maps))
        for c in self.maps:
            c["max_pad"] = 39
        limited = compare(self.maps)
        self.assertEqual(limited["before_integer"]["minimum_conflicts"], 1)
        self.assertEqual(limited["tied_V_Q0_and_selected_D"]["common"], [])

    def test_minimal_constraints_using_raw_separations(self):
        # In the two-row construction all layouts with the original V
        # have the same XOR bound, no read constraint and distinct groups.
        # At p<=39 an even difference occurs in at least one partition.
        for c in self.maps:
            c["max_pad"] = 39
        signature = {}
        for p in range(40):
            coords = [[(128 + p) * r + x for x in range(16)] for r in (0, 1, 4, 5)]
            if any(
                len({x // 8 for x in a}) != 2 or len({x // 32 for x in a}) != 1
                for a in coords
            ):
                continue
            a, b, c, d = (points[0] // 32 for points in coords)
            deltas = [c - a, d - b, b - a, d - c]
            signature[p] = {
                name
                for name, unit in (("binary", 2), ("slice_mod", 4))
                if any(k % unit == 0 for k in deltas)
            }
        proof = compare(self.maps, minimal=True)["obligations"]
        self.assertEqual(
            {r["pad"]: set(r["witnesses"]) for r in proof["failures"]}, signature
        )
        self.assertEqual(
            [c["required"] for c in proof["minimal_conflicts"]],
            [["binary"], ["slice_mod"]],
        )
        for mask in product((False, True), repeat=len(proof["tests"])):
            subset = {k for flag, k in zip(mask, proof["tests"], strict=True) if flag}
            hit = all(subset & v for v in signature.values())
            self.assertEqual(
                hit,
                any(set(c["required"]) <= subset for c in proof["minimal_conflicts"]),
            )

    def test_two_separate_protections_can_be_jointly_necessary(self):
        from padding_your_kernel.launch_audit import _cover

        gap = _cover({0: {"binary"}, 8: {"placement_mod", "slice_mod"}})
        self.assertEqual(
            gap["minimal_conflicts"],
            [
                dict(
                    required=["placement_mod", "binary"],
                    drop={"placement_mod": 8, "binary": 0},
                ),
                dict(
                    required=["binary", "slice_mod"], drop={"binary": 0, "slice_mod": 8}
                ),
            ],
        )
        self.assertEqual(_cover({0: {"group_xor"}, 1: set()})["minimal_conflicts"], [])

    def test_reject_missing_comparability(self):
        with self.assertRaisesRegex(ValueError, "duplicate launch"):
            compare([self.maps[1]] * 2)
        with self.assertRaisesRegex(ValueError, "two or more"):
            compare(self.maps[:1])
        self.maps[0]["domain"][1] -= 1
        with self.assertRaisesRegex(ValueError, "identical"):
            compare(self.maps)
        self.maps[0]["domain"][1] += 1
        for c in self.maps:
            c["accesses"][0]["where"] = "tx < 8"
        with self.assertRaisesRegex(ValueError, "global coordinates"):
            compare(self.maps)

    def test_higher_order_conflicts(self):
        choices = [[1, 2], [2, 3], [1, 3], [1, 2, 3]]
        for family in product(choices, repeat=4):
            actual = _common(family)
            self.assertEqual(
                actual["minimum_conflicts"],
                min(sum(x not in s for s in family) for x in (1, 2, 3)),
            )
            failed = actual.get("conflict")
            if not failed:
                self.assertTrue(actual["common"])
                continue
            self.assertEqual(len(failed), 3)
            self.assertFalse(set.intersection(*(set(family[i]) for i in failed)))
            for i in failed:
                self.assertTrue(
                    set.intersection(*(set(family[j]) for j in failed if i != j))
                )
