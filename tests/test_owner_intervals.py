"""Compare interval sweeps with word-level incidence sets."""

from collections import defaultdict
from itertools import product
from unittest import TestCase

from padding_your_kernel._core.incidence import original
from padding_your_kernel._core.map_selection import _Problem
from padding_your_kernel._core.ownership import isolated_indices, ownership, writes
from padding_your_kernel._core.parametric import Granularity
from padding_your_kernel._core.scalar_maps import grouped


class OwnerIntervals(TestCase):
    def test_exhaustive_boundary_ownership(self):
        for tags in product((None, 0, 1, 2), repeat=5):
            spans = []
            for c, owner in enumerate(tags):
                if owner is None:
                    continue
                if spans and spans[-1][2] == c - 1 and spans[-1][3] == owner:
                    spans[-1] = (0, spans[-1][1], c, owner)
                else:
                    spans.append((0, c, c, owner))
            for base, q in product(range(3), range(1, 6)):
                self.assertEqual(
                    ownership(spans, base, 5, q),
                    literal(
                        ((0, c, w) for c, w in enumerate(tags) if w is not None),
                        base,
                        5,
                        q,
                    ),
                )

    def test_separate_real_owners(self):
        for r, c, guard in [
            ("x", "y", None),
            ("x", "y", "tx%3!=2"),
            ("80-8*bx+tx", "ty+4*by", "ty != 2"),
            ("8*bx+tx", "tx", "tx<2"),
            ("y", "t+16*bx+2*tx", "tx%4<3"),
            ("x//2", "2*y+x%2", "ty<3 and bx%2!=0"),
        ]:
            op = dict(kind="st", row=r, col=c, extent=3)
            if guard:
                op["where"] = guard
            cfg = dict(
                matrix=dict(rows=128, width=180, base=12),
                block=[8, 4],
                grid=[10, 5],
                domain=[0, 77, 1, 19],
                accesses=[op],
            )
            obj = _Problem(grouped(cfg), Granularity(8, 32), 16)
            pts = {
                (r + i * dy, c + i * dx, block)
                for block, requests in original(obj.launch)
                for _, points, n, (dy, dx) in requests
                for i in range(n)
                for r, c in points
            }
            support = writes(obj)
            if len({(r, c) for r, c, _ in pts}) < len(pts):
                self.assertIsNone(support)
                continue
            spans, _ = support
            self.assertEqual(
                sum(end - start + 1 for _, start, end, _ in spans), len(pts)
            )
            valid = []
            for p in range(17):
                for q in (2, 8):
                    ref = literal(pts, 3, 180 + p, q)
                    self.assertEqual(ownership(spans, 3, 180 + p, q), ref)
                    if q == 8 and ref["peak"] <= 1:
                        valid.append(p)
            self.assertEqual(isolated_indices(spans, 3, 180, 8, range(17))[0], valid)


def literal(points, base, pitch, q):
    touched = defaultdict(set)
    for r, c, w in points:
        touched[(base + r * pitch + c) // q].add(w)
    counts = list(map(len, touched.values()))
    return dict(
        units=len(counts),
        shared=sum(n > 1 for n in counts),
        extra_owners=sum(n - 1 for n in counts),
        peak=max(counts, default=0),
    )
