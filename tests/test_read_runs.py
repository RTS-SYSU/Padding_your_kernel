"""The lazy and fully expanded masked implementations must agree, including V and H."""

from collections import Counter
from unittest.mock import patch

from unittest import TestCase

from padding_your_kernel._core.map_selection import solve
from padding_your_kernel._core.parametric import Granularity
from padding_your_kernel._core.read_runs import ReadRuns


def config(a, b=None, base=0):
    return dict(
        matrix=dict(rows=45, width=37, base=base),
        grid=[3, 2],
        block=[9, 4],
        domain=[1, 26, 0, 7],
        accesses=[a] + ([b] if b else []),
    )


def read(row, col, n, **kwargs):
    return dict(kind="ld", row=row, col=col, extent=n, **kwargs)


def counts(series):
    result = Counter()
    for k, n in series.items():
        result[k] += n
    return result


def compare(request):
    cfg, units = request
    a, x = solve(cfg, units, 9)
    with patch(
        "padding_your_kernel._core.masked_profiles.compressed", return_value=False
    ):
        b, y = solve(cfg, units, 9)
    for key in ("pad", "fixed_geometry", "selection"):
        assert a[key] == b[key]
    for key in (
        "reasons",
        "resource_D",
        "primary_pad",
        "reference_pad",
        "after_H",
        "allowance_lines",
        "all_common_line_windows",
        "V",
        "Q",
    ):
        assert a["access_proof"][key] == b["access_proof"][key]
    assert x.masked_ctas == y.masked_ctas
    assert list(map(tuple, x.masked_reads)) == y.masked_reads
    assert x.masked_roles == y.masked_roles
    assert x.read_copies == y.read_copies
    assert x.requests.table == y.requests.table
    assert x.columns == y.columns and x.a == y.a
    for (_, _, s), (_, _, t) in zip(
        x.masked_incidence, y.masked_incidence, strict=True
    ):
        assert isinstance(s, ReadRuns)
        assert counts(s) == t
    for (bid, p, _), (other, q, _) in zip(
        x.reads.blocks(), y.reads.blocks(), strict=True
    ):
        assert (bid, p) == (other, q)
    for p in range(10):
        assert x.reads.full(p) == y.reads.full(p)
        assert x.index_score(p) == y.index_score(p)


class ReadRunsTests(TestCase):
    def test_affine_loop(self):
        for base, sector, line in [(0, 32, 128), (24, 8, 24)]:
            with self.subTest(base=base, sector=sector, line=line):
                for ops in [
                    (read("x//5", "t", 35),),
                    (read("y+5*t", "x", 8, where="tx%3 != 1"), read("3*t+12", "tx", 5)),
                    (
                        read("39-2*t", "30-t", 15, where="x%2==0"),
                        read("12+2*y", "x", 1),
                    ),
                    (read("2*bx+ty", "2*t+ty", 16, where="x//3<8 and ty!=1"),),
                    (read("0", "tx", 8), read("y", "x", 1, where="t==0")),
                    (read("2*y", "x", 2), read("x", "y", 3, where="tx%2 == 1")),
                ]:
                    with self.subTest(ops=ops):
                        compare((config(*ops, base=base), Granularity(sector, line)))

    def test_no_reduction_without_proof(self):
        for a in [
            read("x", "t", 7, where="x < 3*t"),
            read("x", "y-t", 5, clip=True),
            read("x", "y+t%4", 6),
        ]:
            with self.subTest(a=a):
                _, obj = solve(config(a), Granularity(32, 128), 7)
                assert all(not isinstance(b, ReadRuns) for b in obj.masked_reads)

    def test_final_index_checked(self):
        for row in ["2*y+10*t", "y+8-4*t"]:
            with self.subTest(row=row):
                with self.assertRaisesRegex(ValueError, "outside logical"):
                    solve(
                        config(read(row, "x", 6, where="tx!=0")),
                        Granularity(32, 128),
                        5,
                    )
