"""Independent enumeration of all latent allocations and observation ranges."""

from itertools import combinations, product
from unittest import TestCase

from padding_your_kernel.order_consistency import check, across_orders


def literal(columns, M, box, E, L, model, monotone=True):
    options = set()
    for m in product(*(range(a, b + 1) for a, b in box)):
        cols = list(columns)
        if model == "total":
            cols.append(M)
        if model in ("target", "split"):
            cols.append(m)
        if model in ("other", "split"):
            cols.append([a - b for a, b in zip(M, m)])
        order = [
            (i, j)
            for i in range(len(E))
            for j in range(len(E))
            if all((z[i] <= z[j] if monotone else z[i] == z[j]) for z in cols)
        ]
        best = []
        for y in E, L:
            # Search radii directly, checking interval order at every pair.
            for r in range(max(y) + 1):
                if all(max(y[i] - r, 0) <= y[j] + r for i, j in order):
                    best.append(r)
                    break
        options.add(tuple(best))
    return sorted(
        [
            p
            for p in options
            if all(q == p or q[0] > p[0] or q[1] > p[1] for q in options)
        ]
    )


class OrderConsistency(TestCase):
    def test_two_points_and_opposed_responses(self):
        f = [[1, 1]], [1, 1], [(0, 1)] * 2, [0, 3], [5, 0]
        r = check(*f, "target")
        self.assertFalse(r["compatible"])
        self.assertEqual([v["radius"] for v in r["frontier"]], [[0, 3], [2, 0]])
        self.assertTrue(check(*f, "split")["compatible"])
        self.assertEqual(check(*f, "base")["frontier"][0]["radius"], [2, 3])

    def test_pairwise_checks_miss_three_point_inconsistency(self):
        args = [[0] * 4], [1] * 4, [(0, 1)] * 4, [0, 1, 2, 1], [0] * 4
        for a, b in combinations(range(4), 2):
            self.assertTrue(
                check(
                    [[0, 0]],
                    [1, 1],
                    [(0, 1)] * 2,
                    [args[3][a], args[3][b]],
                    [0] * 2,
                    "target",
                )["compatible"]
            )
        target = check(*args, "target")
        self.assertFalse(target["compatible"])
        self.assertEqual(target["conflict"], [0, 1, 2])
        self.assertEqual(target["frontier"][0]["radius"], [1, 0])
        self.assertFalse(check(*args, "split")["compatible"])
        self.assertFalse(check(*args, "split", monotone=False)["compatible"])
        # At fixed total, opposite-signed inputs give comparable target
        # counts. Distinct counts still permit a nonmonotone response.
        self.assertTrue(
            check(
                [[1, 1]],
                [1, 1],
                [(0, 0), (1, 1)],
                [4, 1],
                [2, 7],
                "target",
                monotone=False,
            )["compatible"]
        )

    def test_all_allocations_all_five_models(self):
        values = list(product(range(3), repeat=4))
        total = 0
        for k, M in enumerate(values):
            for variant in range(6):
                columns = [
                    [1] * 4 if variant % 2 == 0 else values[(5 * k + 4 * variant) % 81]
                ]
                E = values[(7 * k + 2 * variant) % 81]
                L = values[(11 * k + 3 * variant) % 81]
                box = [
                    (0, v)
                    if not v or variant < 2
                    else ((i % 2, v) if variant < 4 else (0, v - i % 2))
                    for i, v in enumerate(M)
                ]
                for model in ("base", "total", "target", "other", "split"):
                    args = columns, M, box, E, L, model
                    weaker = check(*args, monotone=False)
                    self.assertEqual(
                        [tuple(w["radius"]) for w in weaker["frontier"]],
                        literal(*args, monotone=False),
                        args,
                    )
                    actual = check(*args)
                    expected = literal(*args)
                    result = [tuple(w["radius"]) for w in actual["frontier"]]
                    self.assertEqual(result, expected, args)
                    self.assertEqual(actual["compatible"], (0, 0) in expected)
                    for w in actual["frontier"]:
                        cols = columns.copy()
                        if model == "total":
                            cols.append(M)
                        if model in ("target", "split", "other"):
                            x, y = w["target"], w["other"]
                            self.assertTrue(
                                all(a <= t <= b for (a, b), t in zip(box, x))
                            )
                            self.assertEqual([a + b for a, b in zip(x, y)], list(M))
                            if model != "other":
                                cols.append(x)
                            if model != "target":
                                cols.append(y)
                        for u, v, d in zip([E, L], [w["E"], w["L"]], w["radius"]):
                            self.assertEqual(max(abs(a - b) for a, b in zip(u, v)), d)
                            self.assertTrue(
                                all(
                                    v[i] <= v[j] or any(c[i] > c[j] for c in cols)
                                    for i, j in product(range(4), repeat=2)
                                )
                            )
                    total += 1
        self.assertEqual(total, 2430)

    def test_no_precision_loss_or_silent_identity_assumption(self):
        n = 2**87 + 7
        out = check(
            [[3] * 4], [n] * 4, [(0, n)] * 4, [0, n, n, 0], [0, 0, 0, 0], "base"
        )
        self.assertEqual(out["frontier"][0]["radius"], [(n + 1) // 2, 0])
        self.assertEqual(
            across_orders({}, equal_bases=True)["excluded"], "two_orders_required"
        )
        rows = dict(forward={"whole": {}}, reverse={"whole": {}})
        for equal in (None, False):
            self.assertIn("excluded", across_orders(rows, equal_bases=equal))
        rows["reverse"]["excluded"] = "cta_restored"
        self.assertEqual(
            across_orders(rows, equal_bases=True)["excluded"], "unqualified_order"
        )
