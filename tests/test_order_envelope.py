from fractions import Fraction
from unittest import TestCase
from itertools import product

from padding_your_kernel.evidence import order_envelope


class OrderEnvelopeTests(TestCase):
    def test_interval_is_sharp_even_for_unequal_drift(self):
        for x, y in product(range(-4, 5), repeat=2):
            a = [dict(l1_miss=5), dict(l1_miss=5 + x)]
            b = [dict(l1_miss=10), dict(l1_miss=10 + y)]
            out = order_envelope(a, b, equal_bases=True)
            m = out["deltas"]["M"]
            lo, hi = [Fraction(*r) for r in m["conditional_interval"]]
            feasible = {d for d in range(-6, 7) if (x - d) * (d - y) >= 0}
            assert set(range(int(lo), int(hi) + 1)) == feasible
            assert m["opposite"] == (x * y < 0)
            assert m["sign"] == int(lo > 0) - int(hi < 0)

    def test_exact_fraction_and_moved_address(self):
        n = 1 << 62
        f = [
            dict(active=n + 2, issue=n, waiting=n),
            dict(active=n + 3, issue=n + 1, waiting=n),
        ]
        b = list(reversed(f))
        out = order_envelope(f, b, equal_bases=True)
        item = out["deltas"]["E/J"]
        assert Fraction(*item["forward"]) == -Fraction(2, n * (n + 1))
        assert out["deltas"]["E"]["sign"] == 0
        assert set(out["opposite"]) == {"E/J", "J", "L/J"}
        for eq in (None, False):
            moved = order_envelope(f, b, equal_bases=eq)
            assert "excluded" in moved
            assert all(
                "conditional_interval" not in e for e in moved["deltas"].values()
            )
            assert moved["opposite"] == out["opposite"]
