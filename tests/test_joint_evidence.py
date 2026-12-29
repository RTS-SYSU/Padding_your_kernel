"""Compare analytic miss feasibility with every integer assignment on small boxes."""

from itertools import product
from unittest import TestCase

from padding_your_kernel._core.response import extra_hits, first_box, models
from padding_your_kernel.evidence import analyze_order


def literal(base, outcomes, misses, box, name, relax):
    valid, votes = set(), [False, False]
    for m in product(*(range(lo, hi + 1) for lo, hi in box)):
        other = tuple(t - x for t, x in zip(misses, m))
        cols = {
            "base": [],
            "total": [misses],
            "target": [m],
            "other": [other],
            "split": [m, other],
        }[name]

        def can(y):
            if y[0] == y[1]:
                return True
            h = int(y[1] > y[0])
            for step, inputs in (
                (relax == "all", list(base.values())),
                (relax != "original", cols),
            ):
                for z in inputs:
                    if z[h] <= z[1 - h]:
                        continue
                    if step or (y[h] - y[1 - h]) * z[1 - h] <= y[1 - h] * (
                        z[h] - z[1 - h]
                    ):
                        return True
            return False

        flags = list(map(can, outcomes.values()))
        votes = [a or b for a, b in zip(votes, flags)]
        if all(flags):
            valid.add(m[1] - m[0])
    return valid, votes


class Joint(TestCase):
    def test_every_assignment(self):
        responses = ((0, 0), (0, 1), (1, 0), (2, 1), (1, 3), (3, 2))
        boxes = [
            ((0, 0), (0, 0)),
            ((0, 2), (0, 3)),
            ((1, 1), (0, 3)),
            ((1, 2), (1, 3)),
            ((2, 2), (0, 0)),
        ]
        for a, b, j, box in product(
            responses, responses, ((1, 1), (3, 4), (5, 1)), boxes
        ):
            base = dict(J=j, T=(4, 4), O=(3, 3), W=(0, 0))
            outcomes, misses = dict(E=a, L=b), (2, 3)
            for name, r in models(base, outcomes, misses, box).items():
                valid, votes = literal(base, outcomes, misses, box, name, "original")
                self.assertEqual([r["E"], r["L"]], votes)
                self.assertEqual(r["separate"], all(votes))
                self.assertEqual(r["joint"], bool(valid))
                self.assertEqual(
                    {i for lo, h in r["delta_m"] for i in range(lo, h + 1)}, valid
                )
                if valid:
                    self.assertEqual(
                        min(abs(1 - v) for v in valid), r["minimum_other_change"]
                    )
                    for w in r["witnesses"].values():
                        self.assertEqual(
                            tuple(map(sum, zip(w["target"], w["other"]))), misses
                        )
                        self.assertTrue(
                            literal(
                                base,
                                outcomes,
                                misses,
                                [(x, x) for x in w["target"]],
                                name,
                                "original",
                            )[0]
                        )
                for relax in ("miss", "all"):
                    values, _ = literal(base, outcomes, misses, box, name, relax)
                    self.assertEqual(r[relax + "_monotone"], bool(values))

    def test_first_hits_and_minimum_relaxation(self):
        outcomes = dict(E=(2, 5), L=(2, 1))
        base = dict(J=(1, 1), T=(4, 4), O=(4, 4), W=(0, 0))
        misses = (3, 3)
        box = [(0, 3), (0, 3)]
        for t, o, k in product(range(5), range(5), range(4)):
            first = [(t, o, k), (o, t, 0)]
            possibilities = {}
            for e in range(9):
                groups = [
                    [
                        m
                        for m in range(4)
                        if max(0, a - m) + max(0, b - 3 + m) <= budget + e
                    ]
                    for a, b, budget in first
                ]
                ref = [[min(v), max(v)] for v in groups] if all(groups) else None
                self.assertEqual(first_box(box, misses, first, e), ref)
                if ref is not None:
                    for name in ("target", "split"):
                        if literal(base, outcomes, misses, ref, name, "original")[0]:
                            possibilities.setdefault(name, e)
            for name in ("target", "split"):
                self.assertEqual(
                    extra_hits(base, outcomes, misses, box, first, name),
                    possibilities.get(name),
                )

    def test_opposite_responses_need_shared_counts(self):
        c = dict(
            passes=1,
            restores=0,
            global_read=7,
            global_write=2,
            l1_miss=3,
            active=6,
            issue=2,
            waiting=3,
        )
        cells = [c, dict(c, active=5, waiting=4)]
        rows = [(4, 3, 1, 1)] * 2
        z = analyze_order(cells, "slower", issued=rows)
        t = z["count"]["target"]
        self.assertTrue(t["excluded_only_jointly"])
        self.assertFalse(t["all_monotone"])
        self.assertTrue(z["count"]["split"]["joint"])
        self.assertFalse(z["wait"]["support"])
        self.assertEqual(
            z["count"], analyze_order(cells, "faster", issued=rows)["count"]
        )
        with self.assertRaises(ValueError):
            analyze_order(cells, first=[[0, 0, 0]] * 2)
        for bad in (
            dict(restores=1),
            dict(restores=None),
            dict(passes=2),
            dict(passes=True),
            dict(waiting=-1),
            dict(issue=0),
            dict(l1_miss=8),
        ):
            rejected = analyze_order([c, dict(c, **bad)], issued=rows)
            self.assertIn("excluded", rejected)
            self.assertNotIn("count", rejected)
        for source in (
            None,
            [(4, 3, 1, 0)] * 2,
            [(5, 1, 1, 1)] * 2,
            [(0, 7, 1, 1)] * 2,
        ):
            z = analyze_order(cells, issued=source)
            self.assertIn("source_excluded", z)
            self.assertNotIn("count", z)
            self.assertIn("whole", z)
        z = analyze_order(cells, issued=rows, first=[[4, 3, 0]] * 2)
        self.assertNotIn("first", z)
        self.assertIn("count", z)
        self.assertIn("first_excluded", z)

    def test_cross_products_above_float_precision(self):
        n = 2**62
        y = dict(E=(n, n + 1), L=(n, n))
        args = dict(responses=y, misses=(0, 0), box=((0, 0), (0, 0)))
        self.assertTrue(models(dict(J=(n, n + 1)), **args)["base"]["joint"])
        self.assertFalse(models(dict(J=(n + 1, n + 2)), **args)["base"]["joint"])
