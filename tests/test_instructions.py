"""Independently declared issue groups are sensitive to holes and multiplicity."""

from copy import deepcopy

from unittest import TestCase
from padding_your_kernel.instructions import project


def example():
    keys = dict(
        kernel="read_and_update",
        cubin="1" * 64,
        target="A",
        pad=3,
        block=[10, 4],
        grid=[3, 2],
    )
    header = dict(**keys, shape=[8, 30], bases={"A": 4096, "B": 8192})
    active = dict(kind="ld", row="y", col="x", where="(x+y+t)%3 != 1")
    operand = dict(
        rows=8,
        width=30,
        element_bytes=4,
        domain=[1, 29, 2, 8],
        phases=[dict(count=2, ops=[active, active])],
    )
    output = dict(
        rows=1,
        width=30,
        element_bytes=4,
        phases=[dict(count=1, ops=[dict(kind="st", row=0, col="x")])],
    )
    return header, dict(
        **keys, source="declared scalar op sites", operands=dict(A=operand, B=output)
    )


class InstructionsTests(TestCase):
    def test_issue_copies_against_direct_address_enumeration(self):
        h, s = example()
        out = project(h, s)
        for p in (0, 3):
            reads = writes = warps = 0
            for by in range(2):
                for bx in range(3):
                    for z in (0, 32):
                        xy = [
                            (bx * 10 + u % 10, by * 4 + u // 10)
                            for u in range(z, min(z + 32, 40))
                        ]
                        writes += len({(8192 + 4 * x) // 32 for x, y in xy})
                        for t in range(2):
                            sectors = {
                                (4096 + 4 * ((30 + p) * y + x)) // 32
                                for x, y in xy
                                if 1 <= x < 29 and y >= 2 and (x + y + t) % 3 != 1
                            }
                            reads += 2 * len(sectors)
                            warps += 2 * bool(sectors)
            assert out["issued"][str(p)] == [reads, 0, 0, writes]
            assert out["operands"]["A"]["warp_instructions"]["ld"] == warps

    def test_unmatched_sites_and_same_total_different_grouping(self):
        h, s = example()
        a = s["operands"]["A"]
        a.pop("domain")
        a["phases"] = [dict(count=1, ops=[dict(kind="ld", row="y", col="x")])]
        single = project(h, s)
        twin = deepcopy(s)
        twin["operands"]["A"]["phases"][0]["ops"] *= 2
        assert project(h, twin)["issued"]["3"][0] == 2 * single["issued"]["3"][0]
        # A reverse lane permutation in the same contiguous group can leave totals unchanged.
        h.update(block=[10, 1], grid=[3, 8])
        s.update(block=h["block"], grid=h["grid"])
        before = project(h, s)
        a["phases"][0]["ops"][0]["col"] = "10*bx+9-tx"
        assert project(h, s)["issued"] == before["issued"]

    def test_invalid_coverage(self):
        for change in [
            "wrong_image",
            "overlap",
            "mismatch",
            "pitch",
            "base",
            "dim",
            "missing",
            "bounds",
        ]:
            with self.subTest(change=change):
                h, s = example()
                a = s["operands"]["A"]
                if change == "wrong_image":
                    s["cubin"] = "2" * 64
                if change == "overlap":
                    h["bases"]["B"] = 4100
                if change == "mismatch":
                    s["block"] = [32, 1]
                if change == "pitch":
                    a["fixed_pad"] = 3
                if change == "base":
                    a["base"] = 0
                if change == "dim":
                    a["rows"] += 1
                if change == "missing":
                    s["operands"].pop("B")
                if change == "bounds":
                    a["phases"][0]["ops"][0]["row"] = "y+2"
                with self.assertRaises(ValueError):
                    project(h, s)

    def test_masked_replication_checks_translated_blocks(self):
        for expr in ["8*bx", "8-8*bx", "8*bx+tx"]:
            with self.subTest(expr=expr):
                keys = dict(
                    kernel="probe",
                    cubin="a" * 64,
                    target="A",
                    pad=3,
                    block=[8, 1],
                    grid=[4, 1],
                )
                op = dict(kind="ld", row=expr, col="tx", where="tx < 3")
                operand = dict(
                    rows=9, width=8, element_bytes=4, phases=[dict(count=1, ops=[op])]
                )
                spec = dict(**keys, source="bounds probe", operands={"A": operand})
                header = dict(keys, shape=[9, 8], bases={"A": 4096})
                with self.assertRaises(ValueError):
                    project(header, spec)
                op["clip"] = True
                assert project(header, spec)["issued"]["0"][0] == (
                    4 if expr.endswith("+tx") else 2
                )
