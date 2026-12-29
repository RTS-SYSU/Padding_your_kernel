"""Small decision and evidence boundaries, without datasets or a device."""

from collections import Counter
from itertools import combinations
from unittest import TestCase

from padding_your_kernel._core.index_demand import dominates, mixed
from padding_your_kernel._core.map_io import calculate
from padding_your_kernel._core.position_cost import joint
from padding_your_kernel._core.position_order import comparison
from padding_your_kernel.evidence import issued_evidence, order_contrast, wait_evidence


class CertificateTests(TestCase):
    def test_zero_excludes_one_rival_without_vetoing_others(self):
        for n, width, ref, pad in ((6, 6, 0, 5), (4, 8, 2, 5)):
            result = calculate(dict(
                matrix=dict(rows=n, width=width), grid=[1, 1], block=[32, 4],
                domain=[0, n, 0, 4], accesses=[dict(kind="ld", row="x", col="t")],
                sector_bytes=4, line_bytes=16, max_pad=9))
            p = result["access_proof"]
            self.assertEqual((p["primary_pad"], p["reference_pad"], p["after_H"]), (0, ref, pad))
            self.assertEqual(result["pad"], pad)
            if n == 6:
                excluded = p["zero_comparison"]["excluded"]
                self.assertEqual([(w["pad"], w["candidate"]) for w in excluded], [(6, 0)])
                self.assertEqual(excluded[0]["strict"]["against_pad"], 6)
            self.assertTrue(p["positions"]["changed"])
            self.assertIsNone(p["supplement"])
            for w in p["positions"]["strict_witnesses"]:
                self.assertLess(w["full_upper"], w["repeat_lower"])

    def test_joint_minima_are_on_the_original_domain(self):
        self.assertEqual(joint({1:(1,4), 2:(2,3)}), ((1,3), []))
        self.assertEqual(joint({1:(1,4), 2:(2,3), 3:(1,3), 4:(1,3)}), ((1,3), [3,4]))

    def test_no_binary_only_improvement_or_trade_across_d_components(self):
        original = (3, 2, 1, 4, 1)
        self.assertFalse(dominates((1, 2, 1, 4, 1), original))
        self.assertFalse(dominates((1, 0, 2, 4, 1), original))
        self.assertTrue(dominates((3, 2, 1, 4, 0), original))

    def test_xor_optimizes_suffix_as_well_as_prefix(self):
        # Exercise interior starts and runs spanning more than one shifted band.
        for tags in ((0, 1, 2, 3, 4, 8, 12, 15, 19, 20), (1, 7, 10, 16, 23, 27, 30)):
            k, f = 16, 4
            best = 0
            for i, j in combinations(range(len(tags)+1), 2):
                for shift in range(k):
                    ids = [v + shift for v in tags[i:j]]
                    peak = sum(max(Counter(z % f for z in ids if z // k == b).values())
                               for b in {z // k for z in ids})
                    best = max(best, peak - (j-i+f-1)//f)
            self.assertEqual(mixed(tags, k, f), best)

    def test_full_and_single_request_counts_do_not_suffice(self):
        before = Counter({(0,)*5+(1,)*3:2, (0,)+(1,)*3:5})
        after = Counter({(2,)*5+(1,)*3:1, (0,)+(1,)*3+(2,)*4:1, (0,1,2,2):5})
        self.assertEqual(comparison(before, after), (False, None))


class MeasurementTests(TestCase):
    def test_strict_sign_and_normalization(self):
        a = dict(active=100, issue=50, waiting=60)
        b = dict(active=90, issue=45, waiting=52)
        self.assertEqual(wait_evidence([a,b], "faster")["sign"], 0)  # E/J unchanged.
        b.update(active=83)
        report = wait_evidence([a,b], "faster")
        self.assertTrue(report["support"])
        self.assertFalse(report["strict_support"])
        b["issue"] = 50
        self.assertTrue(wait_evidence([a,b], "faster")["strict_support"])
        for direction in ("unresolved", None, "slower"):
            self.assertFalse(wait_evidence([a,b], direction)["support"])
        self.assertFalse(wait_evidence([a,b], "faster", excluded="restore")["support"])
        self.assertFalse(wait_evidence([a,{}], "faster")["support"])

    def test_check_both_absolute_totals_before_target_bounds(self):
        x = dict(global_read=12, global_write=7, l1_miss=7)
        y = dict(x,l1_miss=4)
        rows = [(8,4,3,4)]*2
        result = issued_evidence([x,y],rows,first=[(7,3,4)]*2)
        self.assertEqual(result["count_box"], [[3,7],[0,4]])
        self.assertEqual(result["count_delta"], [-7,1])
        self.assertIn("conditional_excluded",result)  # Shared budget is exceeded.
        result = issued_evidence([x,y],rows,first=[(5,2,3)]*2)
        self.assertEqual(result["conditional_box"], [[3,7],[2,4]])
        self.assertEqual(result["conditional_delta"], [-5,1])
        failure = issued_evidence([x,dict(y,global_write=8)],rows)
        self.assertEqual(failure["excluded"],"issued_totals_mismatch")
        self.assertNotIn("count_box",failure)
        self.assertNotIn("count_box",issued_evidence([x,y],rows,excluded="restore"))
        self.assertEqual(issued_evidence([x,y],[(0,12,7,0)]*2)["excluded"],"no_target_read")

    def test_reversed_capture_uses_canonical_layout_keys(self):
        f = [dict(dram_write=10),dict(dram_write=26)]
        r = [dict(dram_write=22),dict(dram_write=15)]
        change = order_contrast(f,r)
        self.assertEqual(list(change),["dram_write"])
        self.assertEqual(change["dram_write"],dict(layout_delta=[16,-7],
                         later_minus_first=[12,11],opposite=True,direction=0))
