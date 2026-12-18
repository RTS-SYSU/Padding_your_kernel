"""L2 TEX read distribution and conditional service tests on one qualified order.

The caller verifies identity, cache/execution eligibility, timing direction
and any translation assumptions. Each cell is a single-pass capture. Extrema
of different counters need not belong to the same instance. All ratios are
exact [numerator, denominator] pairs. No result attributes time to a source.
"""
from fractions import Fraction
from math import ceil

from .bounds import _integer, _ratio, fixed_prices


def _count(data, key):
    if not isinstance(data, dict):
        raise ValueError("expected service counter dictionary")
    value = data.get(key)
    if value is not None and not _integer(value):
        raise ValueError(f"invalid service counter {key}")
    return value


def _range(stats, key, total, n):
    """Enforce attainment of both extrema, including one and two instances."""
    lo, hi = (_count(stats, key + suffix) for suffix in ("_min", "_max"))
    if lo is None or hi is None:
        if total is not None and (
                lo is not None and (lo*n > total or n == 1 and lo != total)
                or hi is not None and not hi <= total <= hi*n):
            raise ValueError(f"inconsistent L2 {key} total and extremum")
        return None
    if lo > hi or n == 1 and lo != hi:
        raise ValueError(f"inconsistent L2 {key} extrema")
    if total is None:
        return None
    if not (n-1)*lo + hi <= total <= (n-1)*hi + lo:
        raise ValueError(f"inconsistent L2 {key} total and extrema")
    return [lo, hi]


def _cell(cell):
    if not isinstance(cell, dict):
        raise ValueError("expected a service counter cell")
    if "passes" in cell and _count(cell, "passes") != 1:
        raise ValueError("instance comparisons require one pass per capture")
    stats = cell.get("l2_instances", {})
    if not isinstance(stats, dict) or (stats and not _integer(stats.get("count"), 1)):
        raise ValueError("invalid L2 instance count")
    n = stats.get("count")
    r, m = _count(cell, "l2_read"), _count(cell, "l2_miss")
    if r is not None and m is not None and r < m:
        raise ValueError("L2 read misses exceed reads")
    reads = _range(stats, "read", r, n)
    misses = _range(stats, "miss", m, n)
    hits = None
    if reads and misses:
        # R_i >= M_i also holds after sorting separately. With min and max
        # removed, this remains necessary for the sums of the middle entries.
        if (reads[0] < misses[0] or reads[1] < misses[1] or
                n > 2 and r - sum(reads) < m - sum(misses)):
            raise ValueError("incompatible L2 read and miss distributions")
        hits = [max(0, reads[0]-misses[1]), reads[1]-misses[0]]
    return dict(count=n, read=r, miss=m, read_bounds=reads, miss_bounds=misses,
                hit_bounds=hits)


def _prefixes(total, limits, n):
    """Exact extrema of every proper descending prefix (in sectors)."""
    lo, hi = limits
    # Smallest prefixes share the remainder evenly between the inner
    # entries. For the largest, fill to hi while leaving lo for the tail.
    q, extra = divmod(total-lo-hi, n-2) if n > 2 else (0, 0)
    return [[hi + (k-1)*q + min(k-1, extra), min(k*hi, total-(n-k)*lo)]
            for k in range(1, n)]


def distribution(left, right):
    """Bound every hit difference and compare sorted *shares* of read misses.

    Only cache eligibility is needed. Missing read counts are never replaced
    with L1 miss counts. A complete set of strict prefix comparisons implies
    strict majorization. The empty set of prefixes gives no such conclusion.
    """
    cells = _cell(left), _cell(right)
    a, b = cells
    if a["count"] is not None and b["count"] is not None and a["count"] != b["count"]:
        raise ValueError("different L2 instance counts")
    n = a["count"] if a["count"] == b["count"] else None
    result = dict(instances=n, hit_delta=None, hit_delta_per_instance=None,
                  prefix_bounds=None, larger_prefixes=[], smaller_prefixes=[],
                  concentration="unavailable")
    for key in ("read", "miss", "read_bounds", "miss_bounds", "hit_bounds"):
        pair = [cell[key] for cell in cells]
        result[key] = None if None in pair else pair
    if result["read"] and result["miss"]:
        result["hit"] = [c["read"]-c["miss"] for c in cells]
        result["hit_delta"] = result["hit"][1]-result["hit"][0]
    if result["hit_bounds"]:
        x, y = result["hit_bounds"]
        result["hit_delta_per_instance"] = [y[0]-x[1], y[1]-x[0]]
    else:
        result["hit_reason"] = "missing_read_bounds" if not result["read_bounds"] else "missing_miss_bounds"

    if not result["miss_bounds"]:
        result["reason"] = "missing_miss_bounds"
    elif n == 1 or not all(result["miss"]):
        result["reason"] = "single_instance" if n == 1 else "zero_total_misses"
    else:
        result["prefix_bounds"] = [_prefixes(c["miss"], c["miss_bounds"], n) for c in cells]
        for k, (x, y) in enumerate(zip(*result["prefix_bounds"]), 1):
            if y[0]*a["miss"] > x[1]*b["miss"]:
                result["larger_prefixes"].append(k)
            if y[1]*a["miss"] < x[0]*b["miss"]:
                result["smaller_prefixes"].append(k)
        result["concentration"] = ("higher" if len(result["larger_prefixes"]) == n-1
                                   else "lower" if len(result["smaller_prefixes"]) == n-1
                                   else "unresolved")
    return result


def _unavailable(reason):
    return dict(excluded=None, growth_cap=None, reason=reason)


def _test(inputs, outcome):
    """Any pairing is bounded by max(candidate max / baseline min, 1).

    fixed_prices applies the same ratio condition as any shared nondecreasing
    response F with F(t*x) <= t*F(x) for t >= 1. Passing it only means that
    this necessary condition did not exclude the proposed explanation.
    """
    for name, pair in inputs.items():
        if pair is None:
            return _unavailable("missing_" + name + "_bounds")
        if pair[0][0] == 0:
            return _unavailable("zero_" + name + "_lower_bound")
    return fixed_prices(inputs, outcome)


def _translation_pairs(translation, cells):
    if not isinstance(translation, dict):
        raise ValueError("expected per-CTA translation intervals")
    sides = []
    for side, cell in zip(("baseline", "candidate"), cells):
        values = translation.get(side)
        if not isinstance(values, (tuple, list)) or not values:
            raise ValueError("missing per-CTA translation intervals")
        total = _count(cell.get("resources", {}), "total")
        if total is not None and len(values) != total:
            raise ValueError("translation scope differs from launch")
        for v in values:
            if not (isinstance(v, (tuple, list)) and len(v) == 2 and
                    _integer(v[0]) and _integer(v[1]) and v[0] <= v[1]):
                raise ValueError("invalid translation miss interval")
        sides.append(values)
    if len(sides[0]) != len(sides[1]):
        raise ValueError("different translation domain counts")
    # Pair by logical CTA. A sum of pointwise lower (upper) bounds remains
    # a safe lower (upper) bound when service orders couple the CTAs.
    totals = tuple([sum(col) for col in zip(*values)] for values in sides)
    return dict(per_cta=list(zip(*sides)), total=[totals])


def _joint(pairs, prices, outcome, rm):
    """Extend the read model with either CTA coordinates or one total."""
    if rm["excluded"] is None:
        return _unavailable(rm["reason"])
    if any(x[0] == 0 and y[1] > 0 for x, y in pairs):
        return _unavailable("zero_translation_lower_bound")
    # Coordinates with candidate upper bound zero cannot explain an increase.
    active = [(x[0], y[0], y[1]) for x, y in pairs if y[1]]
    if not active:
        return dict(rm, translation_cap=None, reason="zero_candidate_translation")
    tau = max(Fraction(upper, lo) for lo, _, upper in active)
    # A single extremal ratio suffices even if the busiest CTA changes.
    result = fixed_prices(dict(prices, translation=(tau.denominator, tau.numerator)), outcome)
    result["translation_cap"] = _ratio(tau)
    if not rm["excluded"]:
        return result
    rho = Fraction(outcome[1], outcome[0])
    if result["excluded"]:
        # At least one baseline coordinate must drop this much to make
        # a sufficient ratio possible with unchanged candidate upper bounds.
        result["baseline_drop_min"] = min(lo - int(upper/rho) for lo, _, upper in active)
        return result
    # At least one CTA (or the total) has to reach the observed ratio.
    # The two separate minima need not be witnessed by the same CTA.
    possible = [(ceil(rho*lo), floor) for lo, floor, upper in active if upper >= rho*lo]
    result["candidate_required_min"] = min(need for need, _ in possible)
    result["candidate_over_floor_min"] = min(max(0, need-floor) for need, floor in possible)
    lam = Fraction(*rm["growth_cap"])
    # First bound: relative drop after replacing T1 by T0 in the model.
    # Second bound: only for max of nonnegative affine costs, on a winning
    # candidate branch. Neither quantity estimates measured time shares.
    result["reversion_drop_min"] = _ratio(1-lam/rho)
    result["weighted_share_min"] = _ratio((1/lam-1/rho)/(1/lam-1/tau))
    return result


def _models(y, reads, misses, hits):
    m = dict(miss=misses)
    return dict(M=_test(m, y), RM=_test(dict(m, read=reads), y),
                HM=_test(dict(m, hit=hits), y))


def _diagnose(y, data, s, translation):
    if None in y:
        return dict(reason="missing_outcome")
    result = dict(counts=y, ratio=_ratio(Fraction(y[1], y[0])) if y[0] else None)
    if not y[0] or y[1] <= y[0]:
        return dict(result, reason="zero_baseline_outcome" if not y[0] else "no_growth")
    # A totals-only response ignores distribution. Keep this narrower
    # question distinct, even where missing extrema prevent an instance test.
    def exact(pair):
        return None if pair is None else [[v,v] for v in pair]

    result["totals"] = _models(y, exact(data["read"]), exact(data["miss"]), exact(data.get("hit")))
    result.update(_models(y, data["read_bounds"], data["miss_bounds"], data["hit_bounds"]))
    if result["RM"]["excluded"] and result["HM"]["excluded"] is False:
        # Necessary upper bound on q when each miss costs at least q times
        # a hit. RM tests q=1, HM tests q=0. Here their answers differ.
        m0, m1 = data["miss_bounds"]
        h0, h1 = data["hit_bounds"]
        result["q_max"] = _ratio(Fraction(h1[1]*y[0] - h0[0]*y[1],
                                          m0[1]*y[1] - m1[0]*y[0]))
    if data["read"] is None and None not in s and data["miss"] and data["miss"][0] == data["miss"][1]:
        # Only a total-only explanation with unchanged M is covered here.
        # No equality between missing R and observed L1 misses S is assumed.
        result["missing_read_gap_min"] = max(0, ceil(Fraction(s[0]*y[1]-s[1]*y[0], sum(y))))
    if translation is not None:
        rm = dict(miss=data["miss_bounds"], read=data["read_bounds"])
        result["translation"] = {k:_joint(v, rm, y, result["RM"]) for k,v in translation.items()}
    return result


def service_report(left, right, *, translation=None):
    """Check growth of peak active and total non-issue scheduler cycles.

    left/right are baseline/candidate raw cells of a qualified order.
    l2_instances holds count and the optional read_min/max, miss_min/max.
    M, RM, HM test instance misses, reads plus misses, or hits plus misses.
    totals repeats these tests using a single global amount per counter.
    translation, if supplied, gives one [lo, hi] per logical CTA on each
    side under the same independently specified translation model.
    """
    cells = (left, right)
    data = distribution(*cells)
    peaks, empty = [], []
    for cell in cells:
        peak = _count(cell.get("scheduler_peaks", {}), "active_max")
        b, j = _count(cell, "active"), _count(cell, "issue")
        if b is not None and ((j is not None and b < j) or (peak is not None and peak > b)):
            raise ValueError("inconsistent scheduler counters for service")
        peaks.append(peak)
        empty.append(b-j if None not in (b, j) else None)
    if None not in empty and left["issue"] != right["issue"]:
        raise ValueError("service test requires equal issue counts")
    s = [_count(c, "l1_miss") for c in cells]
    pairs = None if translation is None else _translation_pairs(translation, cells)
    return dict(distribution=data, active_max=_diagnose(peaks, data, s, pairs),
                empty=_diagnose(empty, data, s, pairs))
