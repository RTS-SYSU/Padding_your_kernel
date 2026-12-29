"""Literal, small-domain checks of selection from scalar coordinate maps."""

import unittest
from collections import Counter, defaultdict
from copy import deepcopy
from functools import lru_cache
from itertools import combinations, product

from padding_your_kernel._core.map_io import calculate, loads
from padding_your_kernel._core.map_selection import select_maps


def rows(n=4096, width=4096, block=256):
    return dict(
        matrix=dict(rows=n, width=width),
        grid=[(n + block - 1) // block, 1],
        block=[block, 1],
        domain=[0, n, 0, 1],
        accesses=[dict(kind="ld", row="x", col="t", extent=width)],
    )


def literal_d(labels):
    """Try every sorted subrange and all binary widths until tags separate."""
    ordered = sorted(labels)
    k, worst = 1, 0
    while k <= ordered[-1] - ordered[0]:
        for left, right in combinations(range(len(ordered) + 1), 2):
            peak = max(Counter(z % k for z in ordered[left:right]).values())
            worst = max(worst, peak - (right - left + k - 1) // k)
        k *= 2
    return worst


@lru_cache(None)
def literal_resources(labels):
    """Enumerate phases, subranges and busiest bins independently of DP."""
    result = [literal_d(labels), 0, 0, 0, 0]
    for i, j in combinations(range(len(labels)+1), 2):
        run = labels[i:j]
        for d, size in enumerate((256, 4), 1):
            target = (len(run)+size-1)//size
            plain = max(Counter(x%size for x in run).values())
            result[d] = max(result[d],plain-target)
            for shift in range(256):
                bands = defaultdict(Counter)
                for z in run:
                    bands[(z+shift)//256][(z+shift)%size] += 1
                # Every band can map its busiest residue to the same class.
                worst = sum(max(c.values()) for c in bands.values())
                result[d+2] = max(result[d+2], worst-target)
    return result


def literal_layout(config, blocks, pad):
    """Each block is a list of (direction, [(thread in block, row, col), ...]).

    Coordinates are supplied independently of the expression parser. Enumerate
    every read subset, including those containing requests from different warps.
    """
    m = config["matrix"]
    base, size = m.get("base", 0), m.get("element_bytes", 4)
    sector, line = config["sector_bytes"], config["line_bytes"]
    pitch = m["width"] + pad
    six, coefficients, windows = [0] * 6, [], []
    d = [0]*5
    envelope = defaultdict(int)
    for requests in blocks:
        reads, visited = [], defaultdict(set)
        for kind, active in requests:
            sectors, tags = set(), set()
            direction = int(kind == "st")
            for thread, row, col in active:
                addr = base + size * (row * pitch + col)
                sectors.add(addr // sector)
                tags.add(addr // line)
                visited[thread, direction].add(addr // sector)
            coefficients.extend((len(sectors), len(tags)))
            six[direction] += len(sectors)
            six[4 + direction] += len(tags)
            d = list(map(max, d, literal_resources(tuple(sorted(tags)))))
            if kind == "ld":
                reads.append(tags)
        for (_, direction), seen in visited.items():
            six[2 + direction] += len(seen)
        for count in range(1, len(reads) + 1):
            for subset in combinations(reads, count):
                windows.append(line * len(set.union(*subset)))
                envelope[count] = max(envelope[count], len(set.union(*subset)))
    return coefficients + six[2:4], windows, six, d, envelope


class SelectionFromMaps(unittest.TestCase):
    def check_literal(self, config, blocks):
        actual = calculate(config)
        proof = actual["access_proof"]
        expected = actual["pad"]
        layouts = {p:literal_layout(config, blocks, p) for p in {0, expected}}
        self.assertEqual(actual["pitch_elements"], config["matrix"]["width"] + expected)
        self.assertEqual(proof["status"], "proved")
        self.assertEqual(bool(expected), bool(proof["strict_gain"]))
        u, windows, six, _, q = layouts[expected]
        ref, original, baseline, _, initial = layouts[0]
        self.assertEqual(proof["V"]["per_request"], all(x<=y for x,y in zip(u,ref,strict=True)))
        for i in (2,3):
            self.assertLessEqual(six[i],baseline[i])
        for k, n in q.items():
            self.assertLessEqual(n-initial[k],proof["allowance_lines"])
        diff = max([0]+[x-y for x,y in zip(windows,original,strict=True)])
        self.assertEqual(proof["all_common_line_windows"],diff==0)
        self.assertLessEqual(proof["window_delta_lower_B"],diff)
        self.assertLessEqual(diff,proof["window_delta_upper_B"])
        if proof["window_delta_B"] is not None:
            self.assertEqual(proof["window_delta_B"],diff)
        self.assertLessEqual(expected, proof["search_limit"])
        self.assertLessEqual(proof["search_limit"], config["max_pad"])
        self.assertEqual((proof["D0"], proof["D"]), (layouts[0][3][0], layouts[expected][3][0]))
        self.assertEqual(actual["stability"]["model"], proof["method"])
        compared = actual["stability"]["layouts"]
        self.assertEqual([entry["pad"] for entry in compared], sorted({0, expected}))
        for entry in compared:
            _, windows, six, d, _ = layouts[entry["pad"]]
            self.assertEqual(list(entry["six"]), six)
            self.assertEqual(entry["D"], d[0])
            keys = ("binary","group_mod","slice_mod","group_xor","slice_xor")
            self.assertEqual(entry["resource_D"], dict(zip(keys,d,strict=True)))
            lo, hi = entry["peak_bounds_B"]
            peak = max(windows, default=0)
            self.assertLessEqual(lo, peak)
            self.assertLessEqual(peak, hi)
        return expected

    def test_no_prior_or_model_control(self):
        for field in (
            "selection_conditions", "capacity_kib", "capacity_bytes", "preset", "trace",
            "profile", "measured", "pad", "history", "confidence", "bucket_bytes",
            "window_bytes", "q_bounds", "repeats", "order", "phases",
        ):
            with self.subTest(field=field), self.assertRaises(ValueError):
                calculate(dict(rows(), **{field: {}}))
        for field in ("capacity_bytes", "selection_conditions", "repeats", "pad"):
            with self.assertRaises(TypeError):
                select_maps(rows(), **{field: {}})
        for raw in ('{"a":1,"a":2}', '{"matrix":{"name":1,"name":2}}', "[NaN]", "[Infinity]"):
            with self.assertRaises(ValueError):
                loads(raw)

    def test_common_window_can_grow_while_cardinality_is_protected(self):
        report = calculate(rows(n=32, width=39, block=1))
        self.assertEqual(report["pad"], 1)
        p = report["access_proof"]
        self.assertEqual(p["Q"]["cardinality"]["max_delta"], 0)
        self.assertEqual(p["window_delta_B"], 128)
        self.assertEqual(p["allowance_lines"], 0)
        self.assertFalse(p["all_common_line_windows"])
        witness = p["Q"]["growth_witness"]
        self.assertEqual((witness["baseline_lines"],witness["candidate_lines"]),(1,2))
        self.assertNotIn("pre_run", report)

    def test_large_relabeling_needs_no_exponential_expansion(self):
        from unittest.mock import patch
        from padding_your_kernel._core import common_windows
        pairs = [(frozenset((0, i)), frozenset((1, i+1))) for i in range(1, 101)]
        with patch.object(common_windows, "_closed_unions", side_effect=AssertionError):
            self.assertIsNone(common_windows._violation(pairs))

    def test_complete_rows_even_odd_and_budget(self):
        for width, bound, choice, before, after in (
            (4096, 64, 16, 31, 1),
            (4096, 31, 16, 31, 1),
            (4096, 0, 0, 31, 31),
            (4128, 64, 0, 0, 0),
        ):
            with self.subTest(width=width, budget=bound):
                result = select_maps(rows(width=width), max_pad=bound)
                self.assertEqual(result["pad"], choice)
                proof = result["access_proof"]
                self.assertEqual((proof["D0"], proof["D"]), (before, after))
                self.assertEqual(proof["allowance_lines"], 8192 if choice else 0)
                self.assertEqual(proof["strict_gain"], "position" if choice else None)
                if choice and bound == 64:
                    self.assertEqual(proof["decisions"][-1]["frontier"], [16, 48])
                    d = {x["pad"]:x["resource_D"] for x in proof["supplement"]["candidates"]}
                    self.assertEqual((d[16]["slice_xor"], d[48]["slice_xor"]), (24, 9))
                self.assertEqual(proof["unit_improvements"], [])

    def test_single_column_depends_on_active_lanes_and_offset(self):
        # With two active lanes the position proof wins. In larger groups
        # the first actual resource reduction can precede binary perfection.
        values = {2:(2,2,1), 3:(3,2,1), 6:(6,6,5)}
        for count, col in product((2, 3, 6), (0, 2, 5)):
            config = dict(rows(count, 12, count), sector_bytes=8, line_bytes=24, max_pad=8)
            config["accesses"] = [dict(kind="ld", row="x", col=col)]
            blocks = [[("ld", [(i, i, col) for i in range(count)])]]
            with self.subTest(lanes=count, column=col):
                self.assertEqual(self.check_literal(config, blocks), values[count][(0, 2, 5).index(col)])

    def test_partial_last_line_cannot_be_split_to_gain_alignment(self):
        # Four rows of five elements fill precisely five lines at baseline.
        # A positive gap leaves a hole in the last occupied line of row 0.
        config = dict(rows(4, 5, 4), sector_bytes=8, line_bytes=16, max_pad=17)
        blocks = [[("ld", [(x, x, t) for x in range(4)]) for t in range(5)]]
        self.assertEqual(self.check_literal(config, blocks), 0)

    def test_local_concentration_and_multiple_periods(self):
        # Tags (0, 1, 3) are balanced as a whole at every binary width,
        # yet the suffix (1, 3) collides modulo 2. The first zero is p=3,
        # beyond one line of q=2 elements, with later ties at 7, 11, ...
        config = dict(rows(3, 3, 3), sector_bytes=4, line_bytes=8, max_pad=35)
        config["accesses"] = [dict(kind="ld", row="x", col=0)]
        blocks = [[("ld", [(x, x, 0) for x in range(3)])]]
        # The binary gain alone does not reduce any resource-specific component.
        self.assertEqual(literal_layout(config,blocks,3)[3][0],0)
        self.assertEqual(self.check_literal(config, blocks), 0)

    def test_per_request_increase_cannot_hide_in_totals(self):
        # Stores at columns (0,1), (1,2), (2,3). Total sector touches fall
        # from five to four, but the middle request grows from one to two.
        config = dict(rows(2, 7, 2), sector_bytes=8, line_bytes=16, max_pad=1)
        config["accesses"] = [dict(kind="st", row=1, col="x", dc=c) for c in range(3)]
        blocks = [[("st", [(0, 1, c), (1, 1, c + 1)]) for c in range(3)]]
        self.assertEqual(self.check_literal(config, blocks), 0)

    def test_thread_sectors_and_directions(self):
        # Both broadcasts keep their request counts and share the same line.
        # Stores improve, but each reader now crosses a sector boundary.
        config = dict(rows(2, 3, 2), sector_bytes=8, line_bytes=16, max_pad=1)
        config["accesses"] = [dict(kind="ld", row=1, col=c) for c in (1, 2)]
        config["accesses"].append(dict(kind="st", row=1, col="x"))
        blocks = [[("ld", [(0, 1, c), (1, 1, c)]) for c in (1, 2)]]
        blocks[0].append(("st", [(0, 1, 0), (1, 1, 1)]))
        self.assertEqual(self.check_literal(config, blocks), 0)

    def test_improving_thread_count_with_preserved_windows(self):
        result = calculate(rows(2, 7, 1))
        self.assertEqual(result["pad"], 1)
        self.assertEqual(
            result["access_proof"]["unit_improvements"],
            [dict(component="thread_sectors_ld", baseline=3, selected=2)],
        )

    def test_rebalanced_pair_can_grow_while_full_union_ties(self):
        # Read tags (1,2,2) -> (2,2,3). The full CTA footprint stays at
        # two lines and the store improves, but the final pair splits.
        config = dict(rows(2, 7, 2), sector_bytes=4, line_bytes=16, max_pad=1)
        config["accesses"] = [dict(kind="ld", row=1, col=c) for c in (0, 3, 4)]
        config["accesses"].append(dict(kind="st", row=1, col="x"))
        blocks = [[("ld", [(0, 1, c), (1, 1, c)]) for c in (0, 3, 4)]]
        blocks[0].append(("st", [(0, 1, 0), (1, 1, 1)]))
        self.assertEqual(self.check_literal(config, blocks), 1)
        evidence = calculate(config)["access_proof"]
        self.assertEqual(evidence["window_delta_B"],16)
        self.assertEqual(evidence["allowance_lines"],0)

    def test_window_spans_warps_but_never_blocks(self):
        # Row 1, columns 3 and 4, share an old line but split at p=1.
        # Place them in different warps of one block, then in two blocks.
        for block, choice in ((33, 0), (32, 1)):
            config = dict(rows(33, 7, block), sector_bytes=8, line_bytes=16, max_pad=1)
            config["matrix"]["rows"] = 2
            config["accesses"] = [
                dict(kind="ld", row=1, col="3 + x//32", where="x % 32 == 0"),
                dict(kind="st", row=1, col="x", where="x < 2"),
            ]
            blocks = [[("ld", [(0, 1, 3)]), ("st", [(0, 1, 0), (1, 1, 1)])]]
            if block == 32:
                blocks.append([])
            blocks[-1].append(("ld", [(32 % block, 1, 4)]))
            with self.subTest(block=block):
                self.assertEqual(self.check_literal(config, blocks), choice)

    def test_growing_triple_does_not_imply_growing_cardinality_envelope(self):
        # Baseline read sets {0,1}, {1,2}, {0,2}, {2,3} become
        # {0,1}, {1,2}, {1,3}, {2,3}. Only the first triple grows.
        # Other triples already reach four lines. The store gives a strict V gain.
        config = dict(rows(4, 4, 2), sector_bytes=4, line_bytes=20, max_pad=1)
        config["grid"], config["domain"] = [1, 1], [0, 2, 0, 1]
        config["accesses"] = [
            dict(kind="ld", row="x", col="x"),
            dict(kind="ld", row="x+1", col="x+1"),
            dict(kind="ld", row="2*x+1", col=0),
            dict(kind="ld", row="x+2", col="x+2"),
            dict(kind="st", row=1, col="x"),
        ]
        blocks = [[
            ("ld", [(0, 0, 0), (1, 1, 1)]),
            ("ld", [(0, 1, 1), (1, 2, 2)]),
            ("ld", [(0, 1, 0), (1, 3, 0)]),
            ("ld", [(0, 2, 2), (1, 3, 3)]),
            ("st", [(0, 1, 0), (1, 1, 1)]),
        ]]
        self.assertEqual(self.check_literal(config, blocks), 1)
        self.assertEqual(calculate(config)["access_proof"]["window_delta_B"],20)

    def test_incomparable_primary_vectors_choose_smallest_representative(self):
        # At p=2 only the second store improves. At p=3 both stores
        # improve in line count, but the second needs one extra sector
        # relative to p=2. Neither primary vector dominates the other.
        config = dict(
            matrix=dict(rows=6, width=3, base=8),
            block=[3, 1], grid=[1, 1], sector_bytes=12, line_bytes=24, max_pad=3,
            accesses=[dict(kind="st", row=3, col="x", where="x<2"),
                      dict(kind="st", row=5, col="x")],
        )
        blocks = [[("st", [(0, 3, 0), (1, 3, 1)]), ("st", [(i, 5, i) for i in range(3)])]]
        self.assertEqual(self.check_literal(config, blocks), 2)

    def test_clipped_two_dimensional_masks_and_repeated_visits(self):
        config = dict(
            matrix=dict(rows=2, width=5, element_bytes=2, base=2),
            block=[4, 2], grid=[1, 1], sector_bytes=4, line_bytes=8, max_pad=21,
            accesses=[
                dict(kind="ld", row="y", col="x+t", extent=3, where="(x+t)%3 != y", clip=True),
                dict(kind="st", row="y", col="x+2", clip=True),
            ],
        )
        points = [(4 * y + x, y, x) for y in range(2) for x in range(4)]
        reads = [
            ("ld", [(i, y, x + t) for i, y, x in points if x + t < 5 and (x + t) % 3 != y])
            for t in range(3)
        ]
        write = ("st", [(i, y, x + 2) for i, y, x in points if x + 2 < 5])
        self.check_literal(config, [reads + [write]])

    def test_nonzero_base_partial_blocks_and_variable_units(self):
        for (size, sector, line), width in product(
            ((4, 12, 24), (2, 8, 16), (8, 16, 32), (1, 3, 9)), (5, 7, 9)
        ):
            config = dict(rows(8, width, 3), sector_bytes=sector, line_bytes=line, max_pad=19)
            config["domain"][0] = 1
            config["matrix"].update(element_bytes=size, base=3 * size)
            config["accesses"][0]["extent"] = 4
            blocks = [
                [("ld", [(x - start, x, t) for x in range(max(1, start), min(8, start + 3))])
                 for t in range(4)]
                for start in (0, 3, 6)
            ]
            with self.subTest(size=size, sector=sector, line=line, width=width):
                self.check_literal(config, blocks)

    def test_anonymous_unordered_and_immutable(self):
        data = rows(8, 64, 8)
        data["accesses"].append(dict(kind="st", row="x", col=0))
        original = deepcopy(data)
        a = calculate(data)
        self.assertEqual(data, original)
        b = calculate(
            dict(
                data,
                matrix=dict(data["matrix"], name="xyz"),
                accesses=list(reversed(data["accesses"] * 2)),
            )
        )
        for key in ("stability", "access_proof", "selection", "pad"):
            self.assertEqual(a[key], b[key])

    def test_exact_address_bounds_and_granularity_validation(self):
        data = dict(rows(3, 8, 3), max_pad=4, sector_bytes=8, line_bytes=16)
        high = 2**64 - 3 * (8 + 4) * 4
        decimal = calculate(dict(data, matrix=dict(data["matrix"], base=high)))
        hex_address = calculate(dict(data, matrix=dict(data["matrix"], base=hex(high))))
        self.assertEqual(decimal, hex_address)
        for base in (-1, True, "-1", "0xq", 2, high + 4):
            with self.subTest(base=base), self.assertRaises(ValueError):
                calculate(dict(data, matrix=dict(data["matrix"], base=base)))
        for params in (dict(max_pad=True), dict(max_pad=-1), dict(sector_bytes=2),
                       dict(line_bytes=12), dict(line_bytes=0)):
            with self.subTest(params=params), self.assertRaises(ValueError):
                calculate(dict(data, **params))
