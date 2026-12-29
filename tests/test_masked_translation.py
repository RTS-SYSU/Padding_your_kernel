"""Enumerate literal CTA/lane identities independently of the translation proof."""

from collections import Counter, defaultdict
from unittest import TestCase
from unittest.mock import patch

from padding_your_kernel._core.access_input import MaskedLaunch, parse_description
from padding_your_kernel._core.block_signatures import families
from padding_your_kernel._core.map_selection import _Problem, select_maps
from padding_your_kernel._core.parametric import Granularity
from padding_your_kernel._core.read_positions import copies
from padding_your_kernel._core.scalar_maps import grouped


def source(*maps, width=257, rows=1155, grid=(17, 8), block=(9, 4), domain=None):
    return dict(
        matrix=dict(rows=rows, width=width, base=12),
        grid=grid,
        block=block,
        domain=domain or (0, grid[0] * block[0], 0, grid[1] * block[1]),
        accesses=list(maps),
    )


def read(r, c, where=None, **kwargs):
    item = dict(kind="ld", row=r, col=c, extent=3, **kwargs)
    if where is not None:
        item["where"] = where
    return item


def normalized(steps, q):
    first = next(
        (p for step in steps for _, op in step for p in op.coords if p is not None),
        None,
    )
    if not first:
        return None
    y, x = (i // q * q for i in first)
    return tuple(
        tuple(
            (
                w,
                op.kind,
                tuple(None if p is None else (p[0] - y, p[1] - x) for p in op.coords),
            )
            for w, op in step
        )
        for step in steps
    )


class Translation(TestCase):
    def test_full_lane_sequences(self):
        inputs = [
            source(read("500-y*3-t", "x", "tx%4 < 2 or u == 35")),
            source(read("x//7 + 20*(y%4)", "x%7+t", "not (x%7 != 1 and ty >= 2)")),
            source(read("(12-y)//4+11", "(13-x)%23", "(x%18)//3 == 2")),
            source(read("x//12*2+t", "35-(x%12)*3", "x//12 < x%12 or x == 0")),
            source(read("2*bx+by", "2 * (x%12) + y", "1 <= tx < block_x-2 and y<31")),
            source(
                read("x-2", "y+11", "x%5 < 3", clip=True),
                read("x+1", "y+12", "tx>4", clip=True),
                rows=141,
                domain=(3, 149, 2, 31),
            ),
            source(
                read("16*bx+by*3", "u+1", "2*bx <= x and (tx+1)//2 % 2 != t"),
                read("16*bx+by*3", "u+2", "tx<0"),
            ),
            source(
                read("x", "x", "x<x+1"),
                read("x", "y+tx", "tx == x%block_x"),
                domain=(2, 6, 1, 2),
            ),
            source(
                read("x", "y", "x+2*y+t < 900 and x < 200"), grid=(19, 15), block=(4, 2)
            ),
            source(read("x", "y", "x == 3*y or y < 5"), grid=(19, 11), block=(4, 2)),
            source(read("x", "y", "x != 44"), grid=(20, 7), block=(4, 3)),
            source(read("x", "y", "not (x == 40)"), grid=(20, 7), block=(4, 3)),
            source(read("x", "y", "x < 16 or x > 31"), grid=(20, 7), block=(4, 3)),
            source(
                read("x", "y", "x//3 - x%3 <= y+5 and y%5 < 4"),
                grid=(25, 11),
                block=(5, 4),
            ),
            source(
                read("x", "y", "x+2*y < 71 and t+1 <= x"),
                grid=(19, 15),
                block=(4, 2),
                domain=(2, 74, 1, 29),
            ),
            source(
                read("x//19", "(x*5)%19", "x//19 < 2 + x % 19"),
                grid=(80, 1),
                block=(3, 1),
            ),
        ]
        for cfg in inputs:
            launch, _ = parse_description(grouped(cfg))
            self.assertIsInstance(launch, MaskedLaunch)
            for q in (1, 3, 8, 32):
                with self.subTest(accesses=cfg["accesses"], q=q):
                    literal = Counter()
                    first = {}
                    with patch(
                        "padding_your_kernel._core.access_input._Operation.specialize",
                        lambda op, *args: op,
                    ):
                        for block, steps in launch.physical():
                            key = normalized(steps, q)
                            if key is not None:
                                literal[key] += 1
                                first.setdefault(key, block)
                    fast = Counter()
                    for block, steps, n in launch.representative_blocks(
                        q * 4, allow_empty=True
                    ):
                        key = normalized(steps, q)
                        self.assertEqual(block, first[key])
                        fast[key] += n
                    self.assertEqual(fast, literal)

    def test_corner_proof_and_disjunctive_hole(self):
        from padding_your_kernel._core.block_signatures import _tiles

        def count(where):
            cfg = source(read("x", "y", where), grid=(17, 19), block=(4, 2))
            launch, _ = parse_description(grouped(cfg))
            tiles = list(_tiles(launch, 2))
            self.assertEqual(sum(nx * ny for _, nx, ny, _, _ in tiles), 17 * 19)
            return len(tiles)

        self.assertEqual(count("2*x+y+t < 181 and 3*x-4*y < 406"), 1)
        self.assertEqual(count("x != 12"), 17)
        self.assertEqual(count("x < 12 or x > 13"), 17)

    def test_bounds_on_unseen_blocks_in_both_directions(self):
        for r, c in (("32*bx+tx", "y"), ("64-32*bx", "y"), ("x", "32*by+ty")):
            config = source(
                read(r, c, "tx < 2"), rows=96, width=96, grid=(5, 6), block=(4, 2)
            )
            launch, _ = parse_description(grouped(config))
            self.assertLess(len(families(launch, 32)), 30)
            with self.assertRaises(ValueError):
                list(launch.representative_blocks(128))
            with self.assertRaises(ValueError):
                select_maps(config)
        # Bounds on inactive lanes cannot reject a valid class.
        select_maps(source(read("32*bx+tx", "y", "tx < 2"), rows=66, grid=(3, 1)))

    def test_literal_totals_and_role_masks(self):
        parts = grouped(
            source(
                read("(x//4)*4+t", "x%4 + 8*ty", "u<32 and t <= tx"),
                read("x", "y", "x%5==0 or tx<t"),
                read("x", "x", "u < 0"),
                dict(kind="st", row="x", col="x%9", where="u%3>0"),
                grid=(18, 3),
                domain=(3, 156, 0, 11),
            )
        )
        obj = _Problem(parts, Granularity(12, 36), 15)
        self.assertEqual(obj.read_copies, copies(obj.launch, obj.q))
        for p in range(16):
            totals, masks = [0] * 6, Counter()
            for by in range(obj.launch.grid[1]):
                for bx in range(obj.launch.grid[0]):
                    threads = defaultdict(set)
                    for step in obj.launch.steps(bx, by, with_roles=True):
                        for w, op, role in step:
                            d = int(op.kind == "st")
                            tags = op.units(p, 12)
                            a, b = len(set(tags) - {None}), len(op.touched(p, 36))
                            totals[d] += a
                            totals[4 + d] += b
                            mask = sum(
                                1 << lane
                                for lane, s in enumerate(tags)
                                if s is not None
                            )
                            masks[op.kind, role, mask, (a, b)] += 1
                            for lane, s in enumerate(tags):
                                if s is not None:
                                    threads[d, w, lane].add(s)
                    for (d, _, _), points in threads.items():
                        totals[d + 2] += len(points)
            got = Counter()
            for (d, role, mask, seq), count in obj.requests.table.items():
                got[d, role, mask, seq[p]] += count
            self.assertEqual(got, masks)
            self.assertEqual(tuple(totals), tuple(obj.a[p]))

    def test_very_large_exact_axis(self):
        size = 10**10
        cfg = source(
            read("32*bx", "tx", "tx < 32"),
            rows=32 * size,
            grid=(size, 1),
            block=(32, 1),
        )
        launch, _ = parse_description(grouped(cfg))
        [(block, _, n)] = list(launch.representative_blocks(128))
        self.assertEqual((block, n), ((0, 0), size))
