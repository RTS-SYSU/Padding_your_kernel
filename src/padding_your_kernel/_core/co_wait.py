"""Exact projections for an active scheduler-cycle population.

Assume that each active cycle has 1..u active warps, L marks warp
cycles in long scoreboard, and each issuing cycle needs a non-L warp.
No ordering, warp identity, service time or fit to observed time is used.
"""

from fractions import Fraction


def ceildiv(a, b):
    return -(-a // b)


def difference(a, b):
    return [b[0] - a[1], b[1] - a[0]]


def direction(bounds):
    lo, hi = bounds
    if lo > hi:
        raise ValueError("empty interval")
    return (
        "increase"
        if lo > 0
        else "decrease"
        if hi < 0
        else "equal"
        if lo == hi
        else "unresolved"
    )


def project(b, j, a, long_wait, u):
    """Marginal ranges. X counts all-long cycles with >=2 active warps."""
    if not (
        all(type(k) is int for k in (b, j, a, long_wait, u))
        and u >= 1
        and 0 <= j <= b <= a <= u * b
        and 0 <= long_wait <= a - j
    ):
        raise ValueError("inconsistent cycle population")
    e, n = b - j, a - long_wait
    c0, c1 = max(0, b - n), min(e, long_wait, b - ceildiv(n, u))
    if u == 1:
        x0 = x1 = 0
    else:
        x0 = max(0, c0 - (u * b - a) // (u - 1))
        x1 = min(c1, long_wait - c0, long_wait // 2)
    return dict(
        u=u,
        E=e,
        L=long_wait,
        J=j,
        C=[c0, c1],
        X=[x0, x1],
        LE=[max(c0, long_wait - (u - 1) * j), min(long_wait, u * e)],
    )


def joint_witness(b, j, a, long_wait, u, c, x):
    """A compact population witness or None. Long warps in X and outside C."""
    p = project(b, j, a, long_wait, u)
    if not (
        type(c) is int
        and type(x) is int
        and p["C"][0] <= c <= p["C"][1]
        and 0 <= x <= c
    ):
        return None
    t = max(c + x, a - u * (b - c))
    if (u == 1 and x) or t > min(long_wait, c + (u - 1) * x):
        return None
    return dict(
        solo=c - x,
        multiple=x,
        long_multiple=t - c + x,
        other=b - c,
        issue=j,
        long_other=long_wait - t,
        nonlong=a - long_wait,
    )


def extra_bound(m, k, a, b, cycles, total):
    """Upper bound on active slots beyond the second, under fixed assignment.

    m launched warps, <=k owners, a and b maxima of active warp cycles
    and active cycles, cycles and total their respective cycle and warp-cycle totals.
    """
    if not (0 < b <= a <= total <= min(k * a, m * b) and b <= cycles <= k * b):
        raise ValueError("inconsistent occupancy peaks")
    # A scheduler with fewer than two assigned warps costs either a
    # (empty) or at least a-b (one warp) of total missing capacity.
    cost = min(a, 2 * (a - b))
    deficit = min(2 * k, (2 * (k * a - total)) // cost) if cost else 2 * k
    surplus = m - 2 * k + deficit
    if surplus < 0:
        raise ValueError("too few launched warps")
    extra = min(surplus * b, surplus * a // 3)
    return dict(K=k, peak_A=a, peak_B=b, deficit=deficit, surplus=surplus, extra=extra)


def point(v, warps, blocks):
    """Population projection, then optional fixed-owner bounds."""
    if not set("BJAL") <= v.keys():
        return dict(excluded="missing_population")
    b, j, a, long_wait = (v[k] for k in "BJAL")
    u = min(warps, v.get("U", warps))
    try:
        base = project(b, j, a, long_wait, u)
    except ValueError:
        return dict(excluded="inconsistent_launch_or_device")
    out = dict(device=base, limit="device_and_launch" if "U" in v else "launch_only")
    if not b:
        return dict(out, fixed_stop="empty_launch")
    # Active owners alone can affect the result. S is global stores.
    # R is the hardware number of schedulers per SM, if declared.
    k = min(warps, v.get("K", warps), blocks * v.get("R", warps))
    peak, bp = v.get("j"), v.get("b")
    if (
        not k
        or (bp is not None and not (0 < bp <= b <= k * bp and a <= warps * bp))
        or (
            peak is not None
            and not (0 <= peak <= j <= k * peak and peak <= v.get("b", b))
        )
    ):
        return dict(out, fixed_stop="fixed_assignment_inconsistent")
    out["owners_at_most"] = k
    if peak is not None:
        forced = max(base["LE"][0], long_wait + j - warps * peak)
        if forced > base["LE"][1]:
            return dict(out, fixed_stop="fixed_overlap_inconsistent")
        out["fixed_LE"] = [forced, base["LE"][1]]
    if bp is None or "a" not in v:
        return dict(out, peak_stop="missing_activity_peaks")
    try:
        bound = extra_bound(warps, k, v["a"], bp, b, a)
        if v["a"] > u * bp or a - b < v["a"] - bp or u * b - a < u * bp - v["a"]:
            raise ValueError("activity peak violates hardware cap")
    except ValueError:
        return dict(out, peak_stop="activity_peaks_inconsistent")
    lo, hi = base["X"]
    box = [max(lo, long_wait - b - bound["extra"]), hi]
    if box[0] > box[1]:
        return dict(out, peak_stop="fixed_population_inconsistent")
    out.update(fixed_X=box, allocation=bound)
    return out


def contrast(boxes, j):
    delta = difference(*boxes)
    relative = difference([x * j[1] for x in boxes[0]], [x * j[0] for x in boxes[1]])
    return dict(
        delta=delta, direction=direction(delta), per_issue_sign=direction(relative)
    )


def challenge(pair, boxes):
    """Necessary conditions under the old monotone and bounded-growth hypotheses.

    Compare each column separately. Never fit or select weights.
    """
    high, low = 0, 1
    if boxes[1][0] > boxes[0][1]:
        high, low = 1, 0
    yh, yl = boxes[high][0], boxes[low][1]
    if yh <= yl:
        return dict(excluded="response_intervals_overlap")
    out = dict(higher=high, lower_bound=yh, opposite_upper=yl, tests={})
    if not all({"J", "G", "S", "M", "Q", "D"} <= x.keys() for x in pair):
        return dict(out, excluded="missing_cache_counts")
    cols = [{k: v[k] for k in "JGSMQD"} for v in pair]
    for name, extra in (
        ("read_counts", ()),
        ("hits", ("G-M", "Q-D")),
        ("traffic", ("DR", "DW")),
    ):
        for x, v in zip(cols, pair, strict=True):
            for k in extra:
                if k not in v:
                    return dict(out, stop="missing_" + k)
                x[k] = v[k]
        x, y = cols[high], cols[low]
        outside = [k for k in x if x[k] and not y[k]]
        if outside:
            out["tests"][name] = dict(
                ratio=None,
                larger_over_zero=outside,
                monotone_rejected=False,
                bounded_rejected=False,
            )
            continue
        rho = max([Fraction(1)] + [Fraction(x[k], y[k]) for k in x if y[k]])
        gap = max(0, yh - int(rho * yl))
        out["tests"][name] = dict(
            ratio=[rho.numerator, rho.denominator],
            monotone_rejected=rho == 1,
            bounded_rejected=gap > 0,
            integer_shortfall=gap,
        )
    return out


def participants(pair, arms, boxes):
    """Conditional counting bounds. No matching of physical schedulers."""
    high = int(boxes[1][0] > boxes[0][1])
    low = 1 - high
    x = boxes[high][0]
    if x <= boxes[low][1]:
        return None
    cap, other = pair[high]["b"], pair[low]["b"]
    k = arms[high]["owners_at_most"]
    excess = max(0, 2 * x - pair[low]["L"])
    above = max(0, x - k * other)
    return dict(
        higher=high,
        warp_cycle_floor=excess,
        per_warp_cap=cap,
        min_warps=ceildiv(excess, cap),
        over_other_peak=above,
        min_schedulers=ceildiv(above, cap - other) if above else 0,
    )


def compare(pair, warps, blocks):
    arms = [point(v, warps, blocks) for v in pair]
    if any("excluded" in v for v in arms):
        return dict(arms=arms, excluded="insufficient_population")
    j = [p["J"] for p in pair]
    if min(j) <= 0:
        return dict(arms=arms, excluded="nonpositive_issue")
    de = arms[1]["device"]["E"] - arms[0]["device"]["E"]
    dl = pair[1]["L"] - pair[0]["L"]
    fields = {}
    for label in ("LE", "X", "fixed_LE", "fixed_X"):
        if label.startswith("fixed_"):
            if not all(label in arm for arm in arms):
                continue
            boxes = [arm[label] for arm in arms]
        else:
            boxes = [arm["device"][label] for arm in arms]
        row = fields[label] = contrast(boxes, j)
        if label.endswith("X"):
            a, b = row["delta"]
            row.update(
                other_no_issue=[de - b, de - a], remaining_long=[dl - 2 * b, dl - 2 * a]
            )
            if label == "fixed_X":
                row["participants"] = participants(pair, arms, boxes)
    label = "fixed_X" if "fixed_X" in fields else "X"
    boxes = [
        arm.get("fixed_X") if label == "fixed_X" else arm["device"]["X"] for arm in arms
    ]
    return dict(
        arms=arms,
        delta_E=de,
        delta_L=dl,
        fields=fields,
        basis=label,
        quantities=challenge(pair, boxes),
    )
