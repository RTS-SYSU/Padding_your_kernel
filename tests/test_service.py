"""Self-contained arithmetic checks for the layer-four service bounds."""
from collections import defaultdict
from fractions import Fraction
from itertools import combinations_with_replacement, product
import json
import unittest

from padding_your_kernel._core.service import distribution, service_report


def cell(misses, reads=None, outcome=5):
    row = dict(l2_miss=sum(misses), active=outcome + 1, issue=1,
               scheduler_peaks=dict(active_max=outcome),
               l2_instances=dict(count=len(misses), miss_min=min(misses), miss_max=max(misses)))
    if reads is not None:
        row["l2_read"] = sum(reads)
        row["l2_instances"].update(read_min=min(reads), read_max=max(reads))
    return row


def translation(n, base, lo, hi):
    return dict(baseline=[[base, base]]*n, candidate=[[lo, hi]]*n)


class DistributionTest(unittest.TestCase):
    def test_prefix_extrema_match_every_small_histogram(self):
        for n in range(2, 6):
            histograms = defaultdict(list)
            for values in combinations_with_replacement(range(5), n):
                if sum(values):
                    histograms[sum(values), min(values), max(values)].append(values)
            for family in histograms.values():
                pair = cell(family[0]), cell(family[-1])
                result = distribution(*pair)
                expected = []
                for k in range(1, n):
                    sums = [sum(x[-k:]) for x in family]
                    expected.append([min(sums), max(sums)])
                self.assertEqual(result["prefix_bounds"], [expected, expected])
                self.assertEqual(result["concentration"], "unresolved")

    def test_shares_not_totals_and_no_vacuous_order(self):
        a = cell([1, 2, 3])
        self.assertEqual(distribution(a, cell([2, 4, 6]))["larger_prefixes"], [])
        d = distribution(a, cell([2, 3, 7]))
        self.assertEqual(d["larger_prefixes"], [1])
        self.assertEqual(d["concentration"], "unresolved")
        self.assertEqual(distribution(a, cell([0, 2, 4]))["concentration"], "higher")
        self.assertEqual(distribution(cell([0, 2, 4]), a)["concentration"], "lower")
        for c in (cell([1]), cell([0, 0])):
            self.assertEqual(distribution(c, c)["concentration"], "unavailable")

    def test_hit_extrema_are_conservative_under_all_pairings(self):
        for m, r in product([(0, 1), (2, 1), (1, 1)], [(3, 2), (2, 2), (4, 5)]):
            x, y = cell(m, r), cell([2, 2], [7, 8])
            d = distribution(x, y)
            lo, hi = d["hit_delta_per_instance"]
            for i, j, other in product(m, r, [5, 6]):
                self.assertLessEqual(lo, other - (j-i))
                self.assertGreaterEqual(hi, other - (j-i))
            self.assertEqual(d["hit_delta"], 11 - (sum(r)-sum(m)))

    def test_impossible_aggregate_or_paired_counts(self):
        x = cell([1, 2, 3])
        for y in (cell([1]), cell([0, 0, 4], [2, 2, 2]),
                  cell([1, 5, 8], [2, 4, 9]), dict(x, l2_miss=4),
                  dict(x, l2_instances=dict(count=True)), dict(x, l2_miss=True),
                  dict(x, passes=2), dict(x, l2_instances=dict(count=3,miss_min=4))):
            with self.assertRaises(ValueError):
                distribution(x, y)


class ServiceTest(unittest.TestCase):
    def test_weight_floor_and_fixed_price_sensitivity(self):
        # The largest compatible floor q here is 3/8. Prices (8,3) on
        # hits and misses attain an exact cost ratio of 28 / 20.
        y = service_report(cell([4], [5], 5), cell([4], [6], 7))["empty"]
        self.assertTrue(y["M"]["excluded"])
        self.assertTrue(y["RM"]["excluded"])
        self.assertFalse(y["HM"]["excluded"])
        self.assertEqual(y["q_max"], [3, 8])
        self.assertEqual(y["RM"]["relative_tolerance_min"], [1, 13])
        self.assertEqual(y["RM"]["coefficient_factor_min"], [7, 6])

    def test_no_false_exclusion_when_the_maximizing_branch_moves(self):
        # The model is a max of two different, fixed nonnegative affine
        # forms. The winning instance can change between layouts.
        for coefficient, key in ((2, "RM"), (0, "HM")):
            rows = []
            for m, r in product(product((1, 2), repeat=2), product((3, 5), repeat=2)):
                costs = [h+(coefficient-1)*d for h,d in zip(r, m)]
                rows.append(cell(m, r, max(3+2*costs[0], 3*costs[1])))
            for a,b in product(rows, repeat=2):
                if a["active"] < b["active"]:
                    self.assertFalse(service_report(a,b)["empty"][key]["excluded"])

    def test_exact_boundary_and_unavailable_inputs(self):
        n = 2**60
        a = cell([1], [n], n)
        b = cell([1], [n+1], n+1)
        self.assertFalse(service_report(a,b)["empty"]["RM"]["excluded"])
        b["active"] += 1
        self.assertTrue(service_report(a,b)["empty"]["RM"]["excluded"])
        del b["scheduler_peaks"]
        del b["l2_instances"]["read_min"]
        r = service_report(a,b)
        self.assertEqual(r["active_max"]["reason"], "missing_outcome")
        self.assertTrue(r["empty"]["M"]["excluded"])
        self.assertIsNone(r["empty"]["RM"]["excluded"])
        self.assertTrue(r["empty"]["totals"]["RM"]["excluded"])
        self.assertEqual(r["distribution"]["hit_delta"], 1)
        self.assertIsNone(r["distribution"]["hit_delta_per_instance"])
        self.assertNotIn("missing_read_gap_min", r["empty"])
        self.assertEqual(service_report(a,a)["empty"]["reason"], "no_growth")
        self.assertTrue(service_report({}, {})["empty"]["reason"])
        with self.assertRaises(ValueError):
            service_report(a, dict(b, issue=2))

    def test_equal_totals_allow_different_instance_response(self):
        # A shift in traffic between units is invisible to the total model.
        # A heterogeneous max cost can explain this particular growth.
        x, y = cell([1, 1], [4, 4], 4), cell([1, 1], [2, 6], 6)
        r = service_report(x,y)["empty"]
        self.assertTrue(r["totals"]["RM"]["excluded"])
        self.assertFalse(r["RM"]["excluded"])
        self.assertEqual(r["RM"]["growth_cap"], [3,2])
        for c in (x,y):
            del c["l2_instances"]
        sums = service_report(x,y)["empty"]
        self.assertEqual(sums["totals"], r["totals"])
        self.assertIsNone(sums["RM"]["excluded"])

    def test_only_test_observed_quantities_with_missing_or_zero_denominator(self):
        # L1 cannot fill in a missing TEX read total.
        a = dict(cell([4,4],outcome=10), l1_miss=60)
        b = dict(cell([4,4],outcome=15), l1_miss=50)
        r = service_report(a,b,translation=translation(4,10,11,12))
        self.assertIsNone(r["distribution"]["hit_delta"])
        for key, expected in (("active_max",16), ("empty",16)):
            self.assertTrue(r[key]["M"]["excluded"])
            self.assertIsNone(r[key]["RM"]["excluded"])
            self.assertIsNone(r[key]["HM"]["excluded"])
            self.assertIsNone(r[key]["translation"]["per_cta"]["excluded"])
            self.assertEqual(r[key]["missing_read_gap_min"], expected)
        v = service_report(cell([0, 1], [1, 2]), cell([1, 2], [3, 4], 30))
        self.assertIsNone(v["empty"]["M"]["growth_cap"])
        self.assertIsNone(v["empty"]["RM"]["excluded"])

    def test_instance_bounds_and_translation_costs(self):
        # The largest possible read or miss growth factor is 6/5, below
        # the observed 5/4. The upper translation factor 13/10 exceeds it.
        a = cell([5,5], [20,20], 20)
        b = cell([4,6], [22,22], 25)
        r = service_report(a,b,translation=translation(4,10,11,13))
        self.assertEqual(json.loads(json.dumps(r)), r)
        d = r["distribution"]
        self.assertEqual((d["hit_delta"],d["hit_delta_per_instance"]),(4,[1,3]))
        self.assertEqual(d["larger_prefixes"],[1])
        for key in ("active_max","empty"):
            y = r[key]
            self.assertEqual(Fraction(*y["RM"]["growth_cap"]), Fraction(6,5))
            self.assertEqual(Fraction(*y["HM"]["growth_cap"]), Fraction(6,5))
            self.assertTrue(y["HM"]["excluded"])
            per = y["translation"]["per_cta"]
            self.assertFalse(per["excluded"])
            self.assertEqual(per["candidate_required_min"],13)
            self.assertEqual(per["candidate_over_floor_min"],2)
            self.assertEqual(y["translation"]["total"]["candidate_over_floor_min"],6)
            self.assertEqual(Fraction(*per["weighted_share_min"]), Fraction(13,25))
        limited = service_report(a,b,translation=translation(4,10,11,12))
        self.assertEqual(limited["empty"]["translation"]["per_cta"]["baseline_drop_min"],1)

    def test_cta_level_and_summed_translation_differ(self):
        a = cell([5,5], [20,20], 20)
        b = cell([4,6], [22,22], 25)
        v = dict(baseline=[[2,2]]*4, candidate=[[2,2]]*3+[[3,3]])
        joint = service_report(a,b,translation=v)["active_max"]["translation"]
        self.assertTrue(joint["total"]["excluded"])
        self.assertEqual(joint["total"]["growth_cap"], [6,5])
        self.assertFalse(joint["per_cta"]["excluded"])
        self.assertEqual(joint["per_cta"]["growth_cap"], [3,2])

    def test_cta_order_zero_baseline_and_invalid_translation(self):
        a, b = cell([1],[2],10), cell([1],[2],13)
        v = dict(baseline=[[1,1],[5,5]], candidate=[[1,1],[6,6]])
        per = service_report(a,b,translation=v)["empty"]["translation"]["per_cta"]
        self.assertEqual(per["growth_cap"], [6,5])
        self.assertTrue(per["excluded"])
        v["baseline"][0] = [0,1]
        v["candidate"][1] = [4,4]
        t = service_report(a,b,translation=v)["empty"]["translation"]
        self.assertIsNone(t["per_cta"]["excluded"])
        self.assertTrue(t["total"]["excluded"])
        v["candidate"][0] = [0,0]
        self.assertTrue(service_report(a,b,translation=v)["empty"]["translation"]["per_cta"]["excluded"])
        for bad in (translation(2,1,4,3), translation(0,1,1,1), dict(v,candidate=[[1,2]])):
            with self.assertRaises(ValueError):
                service_report(a,b,translation=bad)
