"""Counterfactuals stay outside the recommendation and replay without CUDA."""

from collections import Counter
from copy import deepcopy
from itertools import combinations, permutations

from unittest import TestCase
from unittest.mock import patch

from padding_your_kernel import contrast as c


def example():
    study = c.plan("JACOBI2D", 3)
    assert [arm["pad"] for arm in study["arms"]] == [0, 64]
    assert study["layouts"] == [0, 56, 64]
    rows = []
    for i in range(3):
        warm = [{str(k): 1.0 for k in study["layouts"]} for _ in (0, 1)]
        row = dict(
            name=study["preset"],
            plan_sha256=c._digest(study),
            device={"id": "gpu"},
            seed=42001 + i,
            checks=152,
            cubin="a" * 64,
            original="b" * 64,
            input_sha256={"A": "c" * 64, "B": "d" * 64},
            output={"B": "e" * 64},
            bases={"A": 4096, "B": 8192},
            warmup=warm,
            events=[],
        )
        for launch, order in c._schedule(study["layouts"], i):
            us = [
                {"0": [2.0] * 3, "56": [1.0] * 3, "64": [3.0] * 3},
                {"0": [4.0] * 3, "56": [3.0] * 3, "64": [2.0] * 3},
            ]
            row["events"].append(dict(launch_order=launch, order=order, us=us))
        rows.append(row)
    return study, rows


class ContrastTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.inputs = example()

    def test_balance(self):
        for n in [2, 3, 4]:
            with self.subTest(n=n):
                layouts = list(range(n))
                all_orders = Counter()
                for i in range(3):
                    schedule = c._schedule(layouts, i)
                    assert len(schedule) == 8
                    assert sum(launch[0] == 0 for launch, _ in schedule) == 4
                    for a, b in combinations(layouts, 2):
                        assert (
                            sum(
                                order.index(a) < order.index(b) for _, order in schedule
                            )
                            == 4
                        )
                    all_orders.update(tuple(order) for _, order in schedule)
                assert set(all_orders) == set(permutations(layouts))
                assert len(set(all_orders.values())) == 1

    def test_pair_and_replay(self):
        study, rows = self.inputs
        with patch.object(
            c, "run_process", side_effect=AssertionError("GPU in replay")
        ):
            result = c.compare(
                study["preset"], 3, replay=dict(plan=study, records=rows)
            )
        out = result["summary"]
        assert len(out["comparisons"]) == 6 and out["checks"] == 456
        for match in out["comparisons"]:
            assert (
                match["baseline_first"] == match["candidate_first"] == match["speedup"]
            )
        assert out["interactions"][1]["ratio"] == 3
        assert out["interactions"][1]["direction"] == "higher"
        with self.assertRaises(ValueError):
            c.paired_records(study, rows, 0)
        view = c.paired_records(study, rows, 1)
        from padding_your_kernel.live import summarize

        assert summarize(64, view)["speedup"] == 2
        assert view[0]["contrast_sha256"] == c._digest(rows[0])
        assert view[0]["parameters"] == study["arms"][1]["parameters"]

    def test_tampering(self):
        for field in [
            "cubin",
            "checks",
            "warmup",
            "seed",
            "bases",
            "order",
            "samples",
            "plan",
            "extra",
        ]:
            with self.subTest(field=field):
                study, rows = deepcopy(self.inputs)
                r = rows[1]
                e = r["events"][0]
                if field == "order":
                    e["order"].reverse()
                elif field == "samples":
                    e["us"][1]["64"][0] = float("nan")
                elif field == "extra":
                    e["us"][0]["37"] = [2.0] * 3
                elif field == "plan":
                    study["arms"][1]["pad"] = 1
                else:
                    r[field] = None
                with self.assertRaises(ValueError):
                    c.summarize(study, rows)

    def test_one_disagreeing_seed_stays_unresolved(self):
        study, rows = deepcopy(self.inputs)
        for e in rows[2]["events"]:
            e["us"][1]["64"] = [8.0] * 3
        result = c.summarize(study, rows)
        assert result["interactions"][1]["direction"] == "unresolved"
        assert result["comparisons"][3]["direction"] == "unresolved"

    def test_menu_only(self):
        for index in [0, True, 100, -1]:
            with self.subTest(index=index):
                with self.assertRaises(ValueError):
                    c.plan("2DCONV", index)
