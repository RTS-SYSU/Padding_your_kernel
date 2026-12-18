"""Layer 3. Integer bounds for a single qualified pair of scheduler records.

A count is guaranteed for any pairing of the two sets of SMSPs. It does
not identify physical IDs.
"""
from collections import Counter
from dataclasses import dataclass, replace
from fractions import Fraction

from .bounds import _difference, _integer, _ratio, check


# Computation budget only. When no SM count was supplied, grid*h may be
# enormous even on a small device. Do not pretend this is a hardware limit.
_MAX_UNSIZED_SUBSETS = 65536


def _ceil(x, y):
    return -(-x // y)


@dataclass(frozen=True)
class _Cell:
    # Upper-case denotes the sum. Each lower-case peak is independent.
    B: int
    J: int
    A: int
    L: int
    b: int
    j: int
    a: int
    l: int
    K: int
    u: int
    active_peak_known: bool
    complete: bool
    single: bool
    launched: int = 0
    r: int = 0

    @property
    def E(self):
        return self.B - self.J

    @property
    def j_min(self):
        return max(0, self.J - (self.K-1)*self.j)

    def fixed(self, grid, warps_per_block):
        # Each SMSP must receive r warps. Reserve that many for every other
        # member of its SM only when all CTAs have separate SMs.
        m = grid * warps_per_block
        r = _ceil(max(0, self.A - (self.K-1)*self.a), self.b)
        remaining = (warps_per_block - (self.K//grid-1)*r if self.single
                     else m - (self.K-1)*r)
        u = min(self.u, remaining)
        check(m >= self.K*r and u > 0 and self.J <= m*self.j and self.A <= m*self.b
              and self.A <= u*self.B and (not self.active_peak_known or self.a <= u*self.b)
              and self.A-self.a <= u*(self.B-self.b),
              "inconsistent fixed warp assignment")
        return replace(self, u=u, r=r, launched=m)

    def subset(self, k):
        """Bounds for any k schedulers. k=K also gives the aggregate bounds."""
        def span(total, peak):
            return max(0, total - (self.K-k)*peak), min(total, k*peak)

        b0, b1 = span(self.B, self.b)
        j0, j1 = span(self.J, self.j)
        a0, a1 = span(self.A, self.a)
        l0, l1 = span(self.L, self.l)
        u = self.u
        a1 = min(a1, u*b1)
        b0 = max(b0, j0, _ceil(a0, u))
        n0, n1 = max(j0, a0-l1), min(self.A-self.L, a1-l0)
        e0, e1 = max(0, b0-j1), min(self.E, b1-j0)
        cap = min(a1, u*j1)
        if self.launched:
            cap = min(cap, self.j*(self.launched - (self.K-k)*self.r))
        w0 = max(0, b0-n1)
        bounds = dict(E=[e0, e1],
                      LE=[max(w0, l0-(u-1)*j1, l0+j0-cap), min(l1, u*e1)],
                      NE=[max(0, n0-cap, e0-l1), min(n1-j0, u*e1)],
                      W=[w0, min(e1, l1, b1-_ceil(n0, u))])
        check(n0 <= n1 and all(lo <= hi for lo, hi in bounds.values()),
              "infeasible scheduler subset")
        return bounds

    def summary(self):
        totals = self.subset(self.K)
        long_min = totals["LE"][0]
        # Index j counts empty cycles with >= j+1 long-waiting warps.
        tail = [_ceil(max(0, long_min-j*self.E), self.u-j) for j in range(self.u)]
        result = dict(u=self.u, r=self.r, totals=totals, long_at_least=tail,
                      peak_empty=[max(self.b-self.j, _ceil(self.E, self.K)),
                                  min(self.E, self.b-self.j_min)])
        if self.u == 2:
            single = 2*self.B - self.A
            result["one_active_empty"] = [max(0, single-self.J), min(single, self.E)]
        return result


def _cell(raw, grid):
    p, res = raw["scheduler_peaks"], raw.get("resources", {})
    check(isinstance(p, dict) and isinstance(res, dict), "invalid scheduler record")
    B, J, A, L = (raw.get(t) for t in ("active", "issue", "warps", "waiting"))
    b, j, h, u = (p.get(t) for t in ("active_max", "issue_max",
                                    "schedulers_per_sm", "max_warps_per_scheduler"))
    check(all(_integer(x, 1) for x in (B, J, A, b, j, h, u)) and _integer(L),
          "invalid scheduler counts or capacity")
    check(all(_integer(res.get(t), 1) and res[t] == grid for t in ("first", "total"))
          and all(_integer(res.get(t), 1) and res[t] <= grid for t in ("first_max", "total_max")),
          "invalid CTA counts")
    sm = raw.get("sm_count", grid)
    check(_integer(sm,1) and grid <= sm*res["first_max"] and grid <= sm*res["total_max"],
          "inconsistent device SM count")
    K = min(grid,sm)*h
    known_a, known_l = "warps_max" in raw, "waiting_max" in raw
    # Unmeasured peak values are upper bounds only, never used as observations
    # in the joint-mean theorem or in a construction preserving exact maxima.
    a = raw.get("warps_max", min(A-B+b, u*b))
    l = raw.get("waiting_max", min(L, a) if _integer(a) else None)
    check(_integer(a, 1) and _integer(l) and 0 < J <= B <= A <= u*B and A-L >= J
          and j <= b <= a <= u*b and l <= a and B-b >= J-j
          and A-a >= B-b and all(m <= s <= K*m for s,m in ((B,b),(J,j),(A,a),(L,l))),
          "inconsistent scheduler totals or peaks")
    cell = _Cell(B, J, A, L, b, j, a, l, K, u, known_a, known_a and known_l,
                 res["first_max"] == res["total_max"] == 1)
    # The scheduler attaining b leaves at most u*(B-b) active warp cycles
    # elsewhere. The one attaining a leaves at least L-l + J-j.
    check(A-a <= u*(B-b) and (not known_a or A-a >= L-l + J-j)
          and (not known_l or l + cell.j_min <= a)
          and j + max(0, L-(K-1)*l) <= a, "inconsistent warp peaks")
    return cell


def _counts(left, right, sizes):
    # If any k members on one side exceed any k on the other, at most k-1
    # pairs can fail to increase. No physical matching keys are required.
    K = left.K
    counts = {t: dict(increase=0, decrease=0) for t in ("E", "LE", "NE", "W")}
    for k in sizes:
        x, y = left.subset(k), right.subset(k)
        for metric, bound in counts.items():
            if y[metric][0] > x[metric][1] and not bound["increase"]:
                bound["increase"] = K-k+1
            if x[metric][0] > y[metric][1] and not bound["decrease"]:
                bound["decrease"] = K-k+1
    return counts


def _joint(left, right, counts, direction):
    # Split the complement into f pairs failing E and g *other* pairs
    # failing LE. The two sets share one budget of L peak deficits.
    K, u = right.K, right.u
    e, le, ne, w = (counts[t][direction] for t in ("E", "LE", "NE", "W"))
    single = left.subset(1)
    base = right.l - (u-1)*right.j
    df = max(0, base - u*single["E"][1])
    dg = max(0, base - single["LE"][1])
    loss = K*right.l - right.L
    # Both classes add one failure per pair. Replacing an expensive pair by
    # an available cheaper one never hurts. Consume the cheaper quota first.
    failures = 0
    for price, quota in sorted(((df,K-e),(dg,K-le))):
        n = min(quota, K-failures, loss//price if price else K)
        failures += n
        loss -= n*price
    both = K - failures
    return dict(E_LE=both, E_W=max(0, e+w-K), E_LE_NE=max(0, both+ne-K))


def _composition(x, y):
    """How many paired SMSPs have higher NE/E and lower LE/E?"""
    if not (x.complete and y.complete):
        return dict(count=0, reason="missing_warp_peaks")
    if not min(c.subset(1)["E"][0] for c in (x,y)):
        return dict(count=0, reason="possibly_zero_empty")
    K = x.K
    e0, e1 = x.b-x.j_min, y.b-y.j_min
    a = Fraction(y.a-y.l-y.u*y.j, e1)
    b = Fraction(x.a-x.l-x.j_min, e0)
    c = Fraction(x.l-(x.u-1)*x.j, e0)
    d = Fraction(y.l, e1)
    margin = min(a-b, c-d)
    if margin <= 0:
        return dict(count=0, reason="no_positive_margin")
    # One L0 deficit may affect both tests. Charge it once to their union.
    loss = (Fraction(K*y.a-y.A, e1) + Fraction(K*x.l-x.L, e0)
            + a*Fraction(K*e0-x.E, e0) + c*Fraction(K*e1-y.E, e1))
    count = max(0, K - loss//margin)
    return dict(count=count, margin=_ratio(margin), loss=_ratio(loss),
                majority_gap=_ratio(max(0, margin-loss/_ceil(K,2))))


def _allocation(c):
    """Construct integer counterexamples, only in the count model.

    Each row is [multiplicity, B_i, J_i, A_i, L_i]. Fill issue cycles with u
    warps. Either one or all u can be outside long waits. This fixes LE at
    two attainable values. Disperse non-long states in the former allocation
    to minimize W or pack them in the latter to maximize W. The construction
    is sufficient only. Failure to find one never tightens an interval.
    """
    if not c.complete or not c.E or not c.single or (c.launched and c.K*c.u > c.launched):
        return None
    sums, peaks = (c.B, c.J, c.A, c.L), (c.b, c.j, c.a, c.l)
    u = c.u
    # One scheduler attains each peak. Balance the remaining amounts.
    def split(total, peak):
        q, r = divmod(total-peak, max(1, c.K-1))
        return [peak] + [q+1]*r + [q]*(c.K-1-r)

    base = [list(row) for row in zip(*(split(s,p) for s,p in zip(sums,peaks)))]
    best = None
    for adjust in (False, True):
        rows = [v.copy() for v in base]
        if adjust and c.K > 2:
            # Transfer residues to one row so sum(ceil(N_i/u))=ceil(N/u).
            # Keep a peak in A and a separate peak in L.
            rows[0][3], rows[1][3] = rows[1][3], rows[0][3]
            for i, row in enumerate(rows[:-1]):
                rem = (row[2]-row[3]) % u
                k, shift = (2,-rem) if i == 1 else (3,rem)
                row[k] += shift
                rows[-1][k] -= shift
        if any(sum(col) != s or max(col) != p for col,s,p in zip(zip(*rows),sums,peaks)):
            continue
        if not all(0 <= j <= b and a-l >= u*j and l >= (u-1)*j
                   and b-j <= a-u*j <= u*(b-j) for b,j,a,l in rows):
            continue
        w0, w1, mixed = 0, 0, True
        for b,j,a,l in rows:
            e, n = b-j, a-l-u*j
            w0 += max(0, b-a+l)
            w1 += min(l, e-_ceil(n, u))
            # With all issue slots non-long, identical margins allow both
            # classes in every empty cycle, or disjoint groups of cycles.
            mixed &= (min(n,l) >= e and _ceil(n,u) + _ceil(l,u) <= e)
        proposal = dict(rows=[[num,*row] for row,num in Counter(map(tuple,rows)).items()],
                        W=[w0,w1], LE=[c.L-(u-1)*c.J, c.L], mixed_or_separate=mixed)
        if not best or (mixed, w1-w0) > (best["mixed_or_separate"], best["W"][1]-best["W"][0]):
            best = proposal
    return best


def _witnesses(left, right):
    x, y = _allocation(left), _allocation(right)
    result = dict(baseline=x, compared=y)
    if x and y:
        # Each extremum can be witnessed separately. Do not infer a joint
        # extremum or a realizable instruction schedule from these examples.
        delta = {t:_difference(x[t], y[t]) for t in ("W","LE")}
        result.update(attained_delta=delta,
                      opposite_signs=[t for t,(lo,hi) in delta.items() if lo < 0 < hi])
    return result


def _report(x, y, limited):
    left, right = x.summary(), y.summary()
    delta = {t:_difference(left["totals"][t], right["totals"][t]) for t in left["totals"]}
    if "one_active_empty" in left and "one_active_empty" in right:
        delta["one_active_empty"] = _difference(left["one_active_empty"],right["one_active_empty"])
    counts = _counts(x, y, (1,x.K) if limited else range(1,x.K+1))
    up, down = _joint(x,y,counts,"increase"), _joint(y,x,counts,"decrease")
    return dict(K=x.K, baseline=left, compared=right, delta=delta, counts=counts,
                joint={t:dict(increase=up[t], decrease=down[t]) for t in up},
                composition=dict(other_up_long_down=_composition(x,y),
                                 other_down_long_up=_composition(y,x)),
                witnesses=dict(baseline=None, compared=None) if limited else _witnesses(x,y))


def scheduler_report(left, right, *, grid, warps_per_block, fixed=False):
    """Analyze an execution-qualified pair in baseline, compared order.

    The caller binds the two records to one kernel, one counter pass per
    launch and one collection order. Never use independent PC samples here.
    The conditional assignment result is separate from the device bound.
    """
    check(_integer(grid,1) and _integer(warps_per_block,1) and type(fixed) is bool,
          "invalid scheduler launch or assumption")
    check(isinstance(left,dict) and isinstance(right,dict) and left.get("issue")==right.get("issue"),
          "inconsistent scheduler pair")
    if "scheduler_peaks" not in left or "scheduler_peaks" not in right:
        return dict(available=False, reason="missing_scheduler_peaks")
    x, y = _cell(left, grid), _cell(right, grid)
    check((x.K,x.u) == (y.K,y.u) and left.get("sm_count")==right.get("sm_count"),
          "different scheduler capacities")
    limited = "sm_count" not in left and x.K > _MAX_UNSIZED_SUBSETS
    result = dict(available=True, device=_report(x,y,limited))
    if limited:
        result["subset_limit"] = dict(reason="large_grid_missing_sm_count", sizes=[1,x.K])
    if not (x.complete and y.complete):
        result["reason"] = "missing_warp_peaks"
    if fixed:
        try:
            result["fixed"] = _report(x.fixed(grid,warps_per_block),
                                      y.fixed(grid,warps_per_block), limited)
        except ValueError as exc:
            result["fixed_exclusion"] = str(exc)
    return result
