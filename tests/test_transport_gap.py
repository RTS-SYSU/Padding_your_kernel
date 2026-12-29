"""Check sharp Hall deficiencies independently by permutation, including nonrectangular cuts."""

from unittest import TestCase
from collections import Counter
from itertools import combinations_with_replacement, permutations, product

from padding_your_kernel._core.controls import upper_deficit
from padding_your_kernel._core.request_order import transport


class TransportGapTests(TestCase):
    def test_exact_missing_by_explicit_maximum_matching(self):
        types = [(1, 1), (2, 1), (2, 2), (3, 1), (3, 2), (3, 3)]
        sets = list(combinations_with_replacement(types, 3))
        for left, right in product(sets, repeat=2):
            refs = Counter(left)
            asks = Counter(right)
            gap = upper_deficit(refs, asks)
            missing = min(
                sum(s < x or h < y for (s, h), (x, y) in zip(left, p))
                for p in permutations(right)
            )
            assert gap["minimum_unmatched"] == missing
            assert transport(refs, asks) == (missing == 0)

            def evaluate(points):
                return sum(
                    any(s >= a and h >= b for a, b in gap["frontier"])
                    for s, h in points
                )

            assert missing == evaluate(right) - evaluate(left)
            assert gap["histogram"] == [
                [s, h, refs[s, h], asks[s, h]] for s, h in sorted(set(left + right))
            ]

    def test_one_quadrant_cannot_witness_every_deficit(self):
        # The masses agree. Every individual quadrant is supplied. Their union is not.
        n = 10**30
        before = {(2, 1): n, (4, 2): n}
        after = {(2, 2): n, (4, 1): n}
        proof = upper_deficit(before, after)
        assert proof["minimum_unmatched"] == n
        assert proof["frontier"] == [[2, 2], [4, 1]]
        assert (proof["baseline"], proof["candidate"]) == (n, 2 * n)
