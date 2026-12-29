"""Check reduction identities independently of observed kernel performance."""

from collections import Counter
from itertools import product
from unittest import TestCase
from unittest.mock import patch

from padding_your_kernel._core.grouping import read_classes, translated_blocks
from padding_your_kernel._core.incidence import _runs
from padding_your_kernel._core.index_demand import CacheGeometry
from padding_your_kernel._core.map_selection import select_maps
from padding_your_kernel._core.model import Access, Launch, Phase
from padding_your_kernel._core.parametric import Matrix, Granularity
from padding_your_kernel._core.placement import Pressure, placement
from padding_your_kernel._core.window_demand import maximal_supports, _spans


def physical(launch):
    for bx, by in product(*(range(n) for n in launch.grid)):
        if any(
            t is not None
            for w in range(launch.warps)
            for t in launch.lanes((bx, by), w)
        ):
            yield bx, by


def signature(launch, block, m, q, p, *, routed):
    points = [
        xy
        for w in range(launch.warps)
        for phase in launch.phases
        for op in phase.ops
        for t in range(phase.count)
        for lane in launch.lanes(block, w)
        for xy in [None if lane is None else op.point(*lane, t)]
    ]
    words = [
        None
        if pt is None
        else m.base // m.element_bytes + pt[0] * (m.width + p) + pt[1]
        for pt in points
    ]
    labels = sorted({x // q for x in words if x is not None})
    ranks = {z: z - labels[0] if routed else i for i, z in enumerate(labels)}
    return tuple(None if x is None else (ranks[x // q], x % q) for x in words)


class Reductions(TestCase):
    def test_phase_sweep_against_every_subset(self):
        from padding_your_kernel._core.placement import band_profiles

        # Shifts can move adjacent runs through previously absent bands.
        for k in (1, 2, 3, 4, 5, 8):
            for bits in range(1, 1 << 10):
                labels = {i - 5 for i in range(10) if bits & (1 << i)}
                full = (bits % 3) * 7
                expected = set()
                for t in range(k):
                    h = Counter(Counter((x + t) // k for x in labels).values())
                    if full:
                        h[k] += full
                    expected.add(tuple(sorted(h.items())))
                self.assertEqual(set(band_profiles(labels, k, full)), expected)

    def test_all_phases_and_budgets(self):
        # Literal sets kept for testing only. Gaps on both sides of k,
        # intervals crossing many complete periods, reflected end fragments.
        for k in (1, 2, 4, 8):
            f = min(k, 4)
            hw = CacheGeometry(groups=k, ways=3, slices=f)
            shapes = []
            baseline = Pressure([set(range(3 * k + 1))], hw)
            for n, distance in product(range(1, 3 * k + 2), range(1, 2 * k + 2)):
                a = 2 + n
                b = a + distance
                spans = [(3, a), (b, b + n), (b + n + 3 * k, b + n + 4 * k + 1)]
                labels = {z for lo, h in spans for z in range(lo, h + 1)}
                fast = Pressure.from_spans([spans], hw)
                expected = [0] * (k + 1)
                for shift in range(k):
                    bands = Counter((z + shift) // k for z in labels)
                    for j in range(k + 1):
                        expected[j] = max(
                            expected[j], sum(min(j, a) for a in bands.values())
                        )
                self.assertEqual(fast.prefix, expected)
                counts = Counter(z % k for z in labels)
                for slots in range(1, 4):
                    slices = [
                        sum(min(slots, counts[g]) for g in range(i, k, f))
                        for i in range(f)
                    ]
                    curve = fast.curve("mod", slots)
                    for budget in range(slots * (k // f) + 1):
                        miss = len(labels) - sum(min(budget, t) for t in slices)
                        self.assertEqual(curve[min(len(curve) - 1, budget)], miss)
                shapes.append(spans)
            ref = Pressure(
                [{z for lo, h in spans for z in range(lo, h + 1)} for spans in shapes],
                hw,
            )
            reduced = Pressure.from_spans(shapes, hw)
            self.assertEqual(placement(baseline, reduced), placement(baseline, ref))

    def test_large_span_does_not_require_a_list_of_lines(self):
        n, k = 10**12, 256
        m = Pressure.from_spans([[(7, 7 + n - 1)]], CacheGeometry())
        self.assertEqual(m.total, n)
        self.assertEqual(m.curve("mod", 4)[-1], n - 4 * k)
        self.assertEqual(m.prefix[1], (n + k - 2) // k + 1)

    def test_warp_masks_row_order_and_all_lifts(self):
        for width, base, q, by in (
            (3, 4, 8, 1),
            (8, 0, 4, 2),
            (41, 12, 8, 3),
            (21, 0, 1, 4),
        ):
            m = Matrix("A", 40, width, base=base, element_bytes=4)
            ops = (
                Access(m, "ld", "x", "t"),
                Access(m, "ld", "y", "t"),
                Access(m, "ld", "y", 0, dr=2),
                Access(m, "st", 3, 0),
            )
            launch = Launch(
                (4, by), (6, 7), (1, 23, 1, 7 * by - 1), (Phase(min(3, width), ops),)
            )
            blocks = list(physical(launch))
            classes = list(read_classes(launch, m, ops, 4 * q))
            for p in range(2 * q + 1):

                def sig(block, routed=False):
                    return signature(launch, block, m, q, p, routed=routed)

                truth = Counter(map(sig, blocks))
                for candidates in (classes, read_classes(launch, m, ops, 4 * q, p)):
                    represented = Counter()
                    for block, n in candidates:
                        represented[sig(block)] += n
                    self.assertEqual(truth, represented)
                self.assertEqual(
                    {sig(b, True) for b in blocks},
                    {sig(b, True) for b in translated_blocks(launch, ops, q)},
                )

    def test_length_tail_and_constant_time_maps(self):
        m = Matrix("A", 8, 40)
        op = Access(m, "ld", "x", "t", dc=3)
        self.assertEqual(list(_runs(op, 16, 8)), [(0, 5), (5, 8), (13, 3)])
        self.assertEqual(list(_runs(Access(m, "ld", "x", 0), 16, 8)), [(0, 16)])
        self.assertEqual(
            list(_runs(Access(m, "ld", "t", 0), 4, 8)), [(i, 1) for i in range(4)]
        )

    def test_position_witness_against_uncompressed_stream(self):
        def literal(obj, _):
            for block in physical(obj.launch):

                def rows():
                    for w in range(obj.launch.warps):
                        for step in obj.launch.steps(block, w):
                            for op in step:
                                if any(c is not None for c in op.coords):
                                    yield w, op.kind, op.coords, 1

                yield block, 1, rows()

        for width, base, kind in (
            (8, 0, "ld"),
            (12, 4, "ld"),
            (16, 0, "ld"),
            (10, 0, "st"),
            (11, 4, "st"),
        ):
            data = dict(
                matrix=dict(name="A", rows=16, width=width, base=base, element_bytes=4),
                grid=[2, 16],
                block=[8, 1],
                domain=[1, 15, 0, 16],
                accesses=[
                    dict(kind="ld", row="x", col="t", extent=width),
                    dict(kind=kind, row="y", col="t", extent=width - 1, dc=1),
                ],
            )
            args = dict(units=Granularity(sector_bytes=8, line_bytes=16), max_pad=8)
            with patch("padding_your_kernel._core.position_cost.blocks", literal):
                reference = select_maps(data, **args)
            actual = select_maps(data, **args)
            for record in (reference, actual):
                details = record["access_proof"]["supplement"]
                if details:
                    details.pop("position_scan")
            self.assertEqual(actual, reference)

    def test_one_warp_with_different_read_rows(self):
        data = dict(
            matrix=dict(name="M", rows=1024, width=1024, element_bytes=4),
            grid=[32, 1024],
            block=[32, 1],
            accesses=[dict(kind="ld", row=r, col="t", extent=1024) for r in ("x", "y")],
        )
        result = select_maps(data)
        proof = result["access_proof"]
        self.assertEqual(
            (result["pad"], proof["strict_gain"], proof["allowance_lines"]),
            (16, "position", 272),
        )
        scan = proof["supplement"]["position_scan"]
        self.assertTrue(scan["complete"])
        self.assertEqual(scan["represented_blocks"], 32768)
        self.assertEqual(scan["represented_requests"], 32768 * 2048)
        self.assertLess(scan["block_classes"], scan["represented_blocks"])
        self.assertLess(scan["request_runs"], scan["represented_requests"])

    def test_subset_pruning_keeps_all_capacity_curves(self):
        for q in (2, 3, 4, 8):
            large = tuple((i, 2 * i, 2 * i + 1 + i % 3) for i in range(12))
            shifted = [
                tuple((r + q, a + 2 * q, b + 2 * q) for r, a, b in large[j:])
                for j in range(1, len(large))
            ]
            groups = [large, *shifted, large[:4], large[:9], ((0, 0, 2), (1, 4, 8))]
            small = list(maximal_supports(groups, q))
            self.assertLess(len(small), len(groups))
            for base, pitch in product((1, 6), (41, 61, 120)):
                hw = CacheGeometry(8, 4, 2)
                old, new = [
                    Pressure.from_spans((_spans(g, base, pitch, q) for g in seq), hw)
                    for seq in (groups, small)
                ]
                self.assertEqual(old.facts, new.facts)
                for model, ways in product(("mod", "permutation"), range(5)):
                    a, b = old.curve(model, ways), new.curve(model, ways)
                    self.assertEqual(
                        [a[min(i, len(a) - 1)] for i in range(ways * 4 + 1)],
                        [b[min(i, len(b) - 1)] for i in range(ways * 4 + 1)],
                    )

    def test_diagonals_cross_row_sharing_and_moving_columns(self):
        from types import SimpleNamespace
        from padding_your_kernel._core.window_demand import _segments

        for width, q, base in ((37, 8, 24), (9, 4, 4), (7, 8, 0), (80, 8, 0)):
            m = Matrix("A", 96, width, base=base)
            nx = max(1, (width - 2) // 3)
            ops = (
                Access(m, "ld", "t", "x"),
                Access(m, "ld", "t", 0),
                Access(m, "ld", "t", width - 1),
                Access(m, "ld", "t", "t"),
                Access(m, "ld", "x", "x"),
                Access(m, "ld", "y", "x", dc=1),
            )
            launch = Launch(
                (3, 2),
                (nx, 3),
                (1, nx * 3, 0, 5),
                (Phase(5, ops[:3]), Phase(4, ops[3:])),
            )
            coords = list(physical(launch))
            pairs = [(phase.count, o) for phase in launch.phases for o in phase.ops]
            for block in coords:
                ranges = _segments(SimpleNamespace(launch=launch), pairs, block)
                expected = {
                    o.point(*lane, t)
                    for length, o in pairs
                    for w in range(launch.warps)
                    for lane in launch.lanes(block, w)
                    if lane is not None
                    for t in range(length)
                }
                self.assertEqual(
                    {(r, x) for r, c, d in ranges for x in range(c, d + 1)}, expected
                )
            for p in range(0, 2 * q + 1):
                literal = Counter(
                    signature(launch, b, m, q, p, routed=False) for b in coords
                )
                for mode in (None, p):
                    ref = Counter()
                    for b, n in read_classes(launch, m, ops, 4 * q, mode):
                        ref[signature(launch, b, m, q, p, routed=False)] += n
                    self.assertEqual(literal, ref)
