"""Necessary mixed-target obstruction, compared to the unshortened decision."""

from itertools import product
from unittest import TestCase
from unittest.mock import patch

from padding_your_kernel._core.access_input import parse_description
from padding_your_kernel._core.map_selection import select_maps
from padding_your_kernel._core.mixed_window import obstruction
from padding_your_kernel._core.parametric import Granularity
from padding_your_kernel._core.scalar_maps import grouped


def mixed(width=4, rows=2, where="u>=0"):
    ops = [dict(kind=k, row="x//W", col="x%W", where=where) for k in ("ld", "st")]
    return dict(
        matrix=dict(rows=rows, width=width),
        grid=(1, 1),
        block=(width * rows, 1),
        accesses=ops,
    )


class Mixed(TestCase):
    def test_both_executors_match_literal_solver(self):
        for width, rows, base, units in product(
            (2, 3, 4, 7, 8), (2, 3), (0, 4), (Granularity(8, 32), Granularity(12, 36))
        ):
            cfg = mixed(width, rows, "not (u%W<0) or tx==0")
            cfg["matrix"]["base"] = base
            launch, _ = parse_description(grouped(cfg))
            pre = obstruction(launch, units, 19, vectorize=False)
            self.assertEqual(pre, obstruction(launch, units, 19))
            got = select_maps(cfg, units=units, max_pad=19)
            with patch(
                "padding_your_kernel._core.map_selection.obstruction", return_value=None
            ):
                literal = select_maps(cfg, units=units, max_pad=19)
            self.assertEqual(
                got["stability"]["layouts"], literal["stability"]["layouts"]
            )
            for k in (
                "primary_pad",
                "reference_pad",
                "after_H",
                "V",
                "resource_D",
                "reasons",
                "max_modulus",
            ):
                self.assertEqual(got["access_proof"][k], literal["access_proof"][k])
            if pre is not None:
                self.assertEqual(got["pad"], 0)
                full = got["access_proof"]["obstruction"]["full"]
                sizes = full["max_lines_by_pad"]
                for p in range(20):
                    q = units.line_bytes // 4
                    self.assertEqual(
                        sizes[p if p < q else q + p % q],
                        len(
                            {
                                (base // 4 + r * (width + p) + c) // q
                                for r in range(rows)
                                for c in range(width)
                            }
                        ),
                    )
            else:
                self.assertEqual(got, literal)

    def test_late_survivor_and_inactive_direction(self):
        units = Granularity(8, 32)
        launch, _ = parse_description(grouped(mixed(8, 2)))
        self.assertIsNotNone(obstruction(launch, units, 7))
        self.assertIsNone(obstruction(launch, units, 8))
        self.assertIsNone(obstruction(launch, units, 0))
        cfg = mixed()
        cfg["accesses"][1]["where"] = "x<0"
        launch, _ = parse_description(grouped(cfg))
        self.assertIsNone(obstruction(launch, units, 7))
        cfg["accesses"][0]["where"] = "x<0"
        with self.assertRaisesRegex(ValueError, "no active"):
            select_maps(cfg, units=units)

    def test_checked_wide_terms_and_negative_clipping(self):
        cfg = mixed(4, 2, "t == 0 or x<4")
        for op in cfg["accesses"]:
            op.update(
                row="(x//W + ((-x)//7)*0) + t",
                extent=3,
                clip=True,
                col="x%W + ((2**64) % W)".replace("(2**64)", str(2**64)),
            )
        launch, _ = parse_description(grouped(cfg))
        units = Granularity(8, 32)
        self.assertEqual(
            obstruction(launch, units, 9),
            obstruction(launch, units, 9, vectorize=False),
        )
        cfg["accesses"][0]["col"] = f"(x%W) + (({2**64}*(u%2)) % W)"
        launch, _ = parse_description(grouped(cfg))
        with patch(
            "padding_your_kernel._core.mixed_window._vector",
            side_effect=AssertionError("wide expression vectorized"),
        ):
            self.assertIsNotNone(obstruction(launch, units, 9))
        cfg["accesses"][0]["col"] = "-tx-1"
        cfg["accesses"][0]["clip"] = False
        with self.assertRaisesRegex(ValueError, "active lane"):
            select_maps(cfg, units=units)

    def test_invariant_loop_and_directional_multiplicity(self):
        # One 8-element line covering both 4-element logical rows.
        cfg = mixed()
        for op in cfg["accesses"]:
            op["extent"] = 2**80
        cfg["accesses"].append(dict(cfg["accesses"][1], col="(x%W)+0"))
        launch, _ = parse_description(grouped(cfg))
        units = Granularity(8, 32)
        for vectorize in (False, True):
            layout, proof, _ = obstruction(launch, units, 9, vectorize=vectorize)
            a = 2**80
            self.assertEqual(proof["active_lane_instances"], [8 * a, 16 * a])
            self.assertEqual(layout["six"], [4 * a, 8 * a, 8, 8, a, 2 * a])

    def test_shared_and_direction_specific_projections(self):
        cfg = mixed()
        for op in cfg["accesses"]:
            op.update(extent=3, where="t==0 or u%2==0")
        cfg["accesses"].extend(
            [
                dict(cfg["accesses"][0], where="u>=0"),
                dict(cfg["accesses"][1], where="u<3 and t!=0"),
                dict(cfg["accesses"][1], where="u%2==1", extent=4),
                dict(cfg["accesses"][0], row="(t+x//W)%2", extent=4),
            ]
        )
        launch, _ = parse_description(grouped(cfg))
        units = Granularity(8, 32)
        out = obstruction(launch, units, 9, vectorize=False)
        self.assertIsNotNone(out)
        self.assertEqual(out, obstruction(launch, units, 9))
        with patch(
            "padding_your_kernel._core.map_selection.obstruction", return_value=None
        ):
            direct = select_maps(cfg, units=units, max_pad=9)
        self.assertEqual(direct["fixed_geometry"][0], out[0])

    def test_active_unseen_coordinate(self):
        cfg = mixed()
        cfg["grid"] = (4, 1)
        for op in cfg["accesses"]:
            op["row"] = "32*bx + tx//W"
        with self.assertRaisesRegex(ValueError, "outside logical"):
            select_maps(cfg, units=Granularity(8, 32))
