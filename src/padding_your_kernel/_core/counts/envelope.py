"""Exact finite-sample limits for monotone quantity explanations.

No timings, operator identities, hardware constants or fitted parameters.
See math.md.  A None ratio denotes no finite comparison, even at output zero.
"""

from fractions import Fraction
from itertools import permutations

ONE = Fraction(1)


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _natural(i):
    return type(i) is int and i >= 0


def _pair(v):
    return [v.numerator, v.denominator]


def _scale(a, b, monotone):
    """Least t >= 1 such that a <= t*b. For order only, allow t=1."""
    num = den = 1
    for x, y in zip(a, b, strict=True):
        if x > y:
            if monotone or not y:
                return None
            if x * den > num * y:
                num, den = x, y
    return Fraction(num, den)


def _supplies(low, a, b, strict, ordered):
    """Least target count at the higher point to meet a needed ratio a/b."""
    if ordered:
        return low + 1
    if b == 0:
        return None if low else 1
    return max(1, (a * low + (b if strict else b - 1)) // b)


class Problem:
    """One or two observed orders. Responses share integer miss allocations.

    fixed: n rows of known nonnegative counts.
    responses: name -> n counts.
    bounds: optional (lo,hi) target miss boxes, one per observation.
    totals: optional M vector when both target and remaining misses are columns.
    """

    def __init__(self, fixed, responses, *, bounds=None, totals=None, monotone=False):
        self.n = n = len(fixed)
        _require(1 <= n <= 4 and type(monotone) is bool, "expected 1..4 observations")
        _require(
            all(len(r) == len(fixed[0]) and all(map(_natural, r)) for r in fixed),
            "invalid fixed counts",
        )
        _require(
            responses
            and all(
                isinstance(k, str) and len(y) == n and all(map(_natural, y))
                for k, y in responses.items()
            ),
            "invalid responses",
        )
        self.ys = {k: tuple(v) for k, v in responses.items()}
        self.monotone = monotone
        self.bounds = self.totals = None
        if bounds is not None:
            _require(
                len(bounds) == n
                and all(
                    len(r) == 2 and all(map(_natural, r)) and r[0] <= r[1]
                    for r in bounds
                ),
                "invalid box",
            )
            self.bounds = tuple(map(tuple, bounds))
        if totals is not None:
            _require(
                self.bounds is not None
                and len(totals) == n
                and all(_natural(m) and m >= box[1] for m, box in zip(totals, bounds)),
                "invalid total",
            )
            self.totals = tuple(totals)
        # M is redundant when both m and M-m occur. It discharges comparisons
        # that need no specific allocation and deals with M=0.
        self.fixed = tuple(
            tuple(r) + ((totals[i],) if totals is not None else ())
            for i, r in enumerate(fixed)
        )
        self.scales = {
            (i, j): _scale(self.fixed[i], self.fixed[j], monotone)
            for i in range(n)
            for j in range(n)
            if i != j
        }
        self.denom = max([1] + [v for y in responses.values() for v in y]) * max(
            [1]
            + [v for r in self.fixed for v in r]
            + ([r[1] for r in self.bounds] if self.bounds else [])
        )
        self.indices = tuple(i for i in range(n) if totals is None or totals[i])

    def _requirements(self, q, strict):
        """At most one strongest requirement per ordered pair."""
        wants = {}
        for ij, r in self.scales.items():
            if r is None:
                continue
            i, j = ij
            for y in self.ys.values():
                if not y[i]:
                    continue
                a, b = q.numerator * y[i], q.denominator * y[j]
                gap = a * r.denominator - b * r.numerator
                if gap > 0 or strict and gap == 0:
                    x, z = wants.get(ij, (0, 1))
                    if ij not in wants or a * z > b * x:
                        wants[ij] = a, b
        return wants

    def _admissible(self, q, strict=False, failures=None):
        """Witness to c>=q, or c>q for strict=True. None means impossible."""
        if q > 1 or q == 1 and strict:
            return None
        wants = self._requirements(q, strict)
        if not wants:
            return [] if self.bounds is None else [r[0] for r in self.bounds]
        if self.bounds is None or any(
            not self.totals[i] for i, _ in wants if self.totals is not None
        ):
            if failures is not None:
                failures.append(
                    dict(reason="no_available_column", pairs=sorted(map(list, wants)))
                )
            return None
        for order in permutations(self.indices):
            answer = self._propagate(order, wants, strict, failures)
            if answer is not None:
                return answer
        return None

    def _propagate(self, order, wants, strict=False, failures=None):
        """Least feasible vector in ONE prescribed share order, including ties."""
        m = [0] * self.n
        failure = None
        for rank, h in enumerate(order):
            lo, hi = self.bounds[h]
            for low in order[:rank]:
                if self.totals is None:
                    lo = max(lo, m[low])
                else:
                    tl, th = self.totals[low], self.totals[h]
                    lo = max(lo, (th * m[low] + tl - 1) // tl)
                if (h, low) in wants:
                    step = _supplies(m[low], *wants[h, low], strict, self.monotone)
                    if step is None:
                        failure = "positive_denominator_at_infinite_ratio"
                        break
                    lo = max(lo, step)
                if (low, h) in wants:
                    if self.totals is None:
                        failure = "target_order"
                        break
                    other = tl - m[low]
                    if not other:
                        failure = "no_other_growth"
                        break
                    if self.monotone:
                        limit = other - 1
                    else:
                        a, b = wants[low, h]
                        # If b=0, only zero as denominator yields r=infinity.
                        limit = 0 if not b else (b * other - int(strict)) // a
                    lo = max(lo, th - limit)
            if failure or lo > hi:
                if failures is not None:
                    failures.append(
                        dict(
                            order=list(order),
                            prefix=[m[i] for i in order[:rank]],
                            index=h,
                            floor=lo,
                            upper=hi,
                            reason=failure or "exceeds_upper",
                        )
                    )
                return None
            m[h] = lo
        return m

    def _scores(self, m):
        x = [list(r) for r in self.fixed]
        if self.bounds is not None:
            for i in range(self.n):
                x[i].append(m[i])
                if self.totals is not None:
                    x[i].append(self.totals[i] - m[i])
        c, tight, caps = ONE, [], {}
        for key, y in self.ys.items():
            vals = []
            for i, v in enumerate(y):
                u = Fraction(v)
                for j in range(self.n):
                    if i == j or not v:
                        continue
                    r = _scale(x[i], x[j], self.monotone)
                    if r is None:
                        continue
                    u = min(u, r * y[j])
                    ratio = r * y[j] / v
                    if ratio < c:
                        c, tight = ratio, []
                    if ratio == c and ratio < 1:
                        tight.append(dict(response=key, high=i, low=j, growth=_pair(r)))
                vals.append(_pair(u))
            caps[key] = vals
        return c, tight, caps

    def solve(self, *, explain=False):
        """Exact rational optimum, allocation and supporting comparisons."""
        witness = self._admissible(ONE)
        if witness is None:
            witness = self._admissible(Fraction(0))
            if self.bounds is not None and any(lo != hi for lo, hi in self.bounds):
                left, right = Fraction(0), ONE
                while (right - left) * self.denom**2 >= 1:
                    q = (left + right) / 2
                    m = self._admissible(q)
                    if m is None:
                        right = q
                    else:
                        left, witness = q, m
        c, tight, caps = self._scores(witness)
        why = [] if explain else None
        _require(
            self._admissible(c, strict=True, failures=why) is None,
            "internal error, non-optimal witness",
        )
        out = dict(compatible=c == 1, gap=_pair(1 - c), tight=tight)
        if self.bounds is not None:
            out["m"] = witness
        if explain:
            out.update(caps=caps, better_excluded=why)
        return out

    def maximum_scale(self, high, low):
        """Worst growth for ONE inequality, not a joint response witness."""
        _require(
            _natural(high)
            and _natural(low)
            and high != low
            and max(high, low) < self.n,
            "invalid observation pair",
        )
        v = self.scales[high, low]
        if self.bounds is None or v is None:
            return v
        candidates = [(self.bounds[high][1], self.bounds[low][0])]
        if self.totals is not None:
            candidates.append(
                (
                    self.totals[high] - self.bounds[high][0],
                    self.totals[low] - self.bounds[low][1],
                )
            )
        extra = _scale(
            [x for x, _ in candidates], [y for _, y in candidates], self.monotone
        )
        return None if extra is None else max(v, extra)
