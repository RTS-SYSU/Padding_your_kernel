"""Independent finite checks on raw reading replacements and timing directions."""

from copy import deepcopy
from fractions import Fraction
from itertools import combinations_with_replacement, product
from statistics import median
from unittest import TestCase

from padding_your_kernel.timing_bounds import _minimum, _triplet, sensitivity


def readings(raw):
    # Enumerate the identity of the replaced observation independently.
    values = {median(raw): 0}
    for i, x in product(range(3), [Fraction(1, 2), 1, 2, 3, 4, 8]):
        sample = list(raw)
        sample[i] = x
        values.setdefault(median(sample), 1)
    return values


def possibilities(pair):
    a, b = map(readings, pair)
    return [(Fraction(y, x), i + j) for x, i in a.items() for y, j in b.items()]


def candidate(events, seed):
    return dict(events=events, seed=seed)


def records(a, b):
    return [
        candidate(
            [
                dict(order=order, us={"0": list(a), "7": list(b)})
                for order in [[0, 7], [7, 0]] * 4
            ],
            i,
        )
        for i in range(3)
    ]


def apply(events, edits):
    changed = deepcopy(events)
    for e in edits:
        changed[e["round"]]["us"][str(e["pad"])][e["event"]] = Fraction(*e["us"])
    return median(Fraction(median(r["us"]["7"]), median(r["us"]["0"])) for r in changed)


class TimingBoundsTests(TestCase):
    def test_minimum_by_direct_substitutions(self):
        triples = list(combinations_with_replacement(range(1, 4), 3))
        for a, b in product(triples, repeat=2):
            raw = [(a, b), ((4, 3, 2), (3, 1, 2))]
            ratio = median(Fraction(median(y), median(x)) for x, y in raw)
            if ratio == 1:
                continue
            pair_options = [possibilities(p) for p in raw]
            expect = min(
                (
                    i + j
                    for (x, i), (y, j) in product(*pair_options)
                    if ((x + y) / 2 - 1) * (ratio - 1) <= 0
                ),
                default=None,
            )
            got = _minimum(
                [tuple(_triplet(list(x)) for x in row) for row in raw], 7, ratio < 1
            )
            self.assertEqual(None if got is None else len(got["edits"]), expect)
            if got:
                value = apply(
                    [dict(us={"0": list(x), "7": list(y)}) for x, y in raw],
                    got["edits"],
                )
                self.assertEqual(value, Fraction(*got["resulting_ratio"]))
                self.assertLessEqual((value - 1) * (ratio - 1), 0)

    def test_minimum_reaches_tie_both_directions(self):
        for a, b, sign in [
            ([2, 2, 2], [1, 1, 2], "faster"),
            ([1, 1, 2], [2, 2, 2], "slower"),
        ]:
            r = records(a, b)
            original = deepcopy(r)
            out = sensitivity(7, r, sign)
            self.assertTrue(out["matches_reported"])
            self.assertEqual(out["minimum_replacements"], 5)
            self.assertEqual(out["all_replacements_direction"], "unresolved")
            self.assertEqual(out["split_order_direction"], sign)
            self.assertEqual(r, original)
            for rec, row in zip(r, out["processes"], strict=True):
                edits = row["break_witness"]["edits"]
                self.assertEqual(
                    len({(e["round"], e["pad"]) for e in edits}), len(edits)
                )
                self.assertEqual(apply(rec["events"], edits), 1)

    def test_no_reach_and_orders_need_not_agree(self):
        r = records([10, 12, 11], [2, 1, 3])
        result = sensitivity(7, r, "faster")
        self.assertEqual(result["all_replacements_direction"], "faster")
        self.assertIsNone(result["minimum_replacements"])
        self.assertEqual(result["processes"][0]["range"], [[1, 12], [3, 10]])
        for e in r[0]["events"][::2]:
            e["us"]["7"] = [13] * 3
        result = sensitivity(7, r, "faster")
        self.assertEqual(result["exact_direction"], "faster")
        self.assertEqual(result["split_order_direction"], "unresolved")
        for e in r[0]["events"][1::2]:
            e["us"]["7"] = [30] * 3
        result = sensitivity(7, r, "unresolved")
        self.assertEqual(result["exact_direction"], "unresolved")
        self.assertIsNone(result["minimum_replacements"])

    def test_input_bounds(self):
        for triple in ([1, 2], [1, 0, 3], [1, False, 2], [1, float("nan"), 2]):
            with self.assertRaises(ValueError):
                _triplet(triple)
        with self.assertRaises(ValueError):
            sensitivity(7, records([2] * 3, [1] * 3)[:2], "faster")
