"""What would a compatible split response have to assume?

See routes.md. All constraints concern the SAME order(s), not a population.
"""

from itertools import permutations

if __package__:
    from .envelope import ONE, Problem
else:
    from envelope import ONE, Problem


def _check(x, message):
    if not x:
        raise ValueError(message)


def _clone(p, boxes):
    # The last column is the redundant total introduced in Problem.
    return Problem(
        [r[:-1] for r in p.fixed],
        p.ys,
        bounds=boxes,
        totals=p.totals,
        monotone=p.monotone,
    )


def sources(problem, *, proofs=False):
    """All feasible source patterns for comparisons left open by measured columns."""
    p = problem
    _check(p.totals is not None, "source test needs a split")
    wants = p._requirements(ONE, False)
    _check(p._admissible(ONE) is not None, "no compatible split")
    if not wants:
        return dict(requirements=[], patterns=[""])
    total = p.totals
    other = _clone(p, [(s - u, s - lower) for s, (lower, u) in zip(total, p.bounds)])
    data = {ij: {} for ij in wants}
    patterns = {}
    for order in permutations(p.indices):
        min_m = p._propagate(order, wants)
        min_o = other._propagate(order[::-1], wants)
        _check((min_m is None) == (min_o is None), "permutation symmetry")
        if min_m is None:
            continue
        maximum = [s - u for s, u in zip(total, min_o)]
        _check(all(a <= b for a, b in zip(min_m, maximum)), "reversed source interval")
        seq = ""
        for (i, j), opts in data.items():
            role = "m" if order.index(i) > order.index(j) else "o"
            seq += role
            left, right = (
                (min_m, maximum)
                if role == "m"
                else (min_o, [s - u for s, u in zip(total, min_m)])
            )
            lo, hi = opts.get(role, (left[j], left[i] - left[j]))
            opts[role] = (
                min(lo, left[j]),
                min(hi, left[i] - left[j], right[i] - right[j]),
            )
        patterns.setdefault(seq, min_m)
    _check(patterns, "source patterns missing")
    claims = []
    for (i, j), opts in data.items():
        a, b = wants[i, j]
        claim = dict(high=i, low=j, growth=None if p.monotone else [a, b], options={})
        for role in sorted(opts):
            minimum, seen = opts[role]
            lower = (
                1 if p.monotone or not b else max(1, ((a - b) * minimum + b - 1) // b)
            )
            _check(seen >= lower, "source increase bound")
            claim["options"][role] = dict(
                low_min=minimum,
                rise_min=lower,
                counterpart_max=total[i] - total[j] - lower,
                attained=seen == lower,
            )
        claims.append(claim)
    result = dict(requirements=claims, patterns=sorted(patterns))
    if proofs:
        result["witnesses"] = patterns
    return result


def _box(p, labels, downstream, x, failures=None):
    boxes = []
    for i, ((low, high), (t, o), m, d) in enumerate(
        zip(p.bounds, labels, p.totals, downstream, strict=True)
    ):
        a, b = max(t - x, low), min(m - o + x, high)
        if a > b or t + o > min(m, d) + x:
            if failures is not None:
                failures.append(
                    dict(index=i, lower=a, upper=b, deficit=t + o - min(m, d))
                )
            return None
        boxes.append((a, b))
    return boxes


def _least(n, fn):
    lo, hi = -1, n
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if fn(mid) is None:
            lo = mid
        else:
            hi = mid
    return hi


def coverage(problem, labels, downstream, *, proofs=False):
    """Minimal worst per-launch label deficit, allowing the split to move.

    labels contains independently established disjoint lower bounds FT,FO.
    downstream counts L2 read misses, never a DRAM proxy or L1 total.
    No first-hit budget or bijection between L1 and L2 events is assumed.
    """
    p = problem
    _check(
        p.totals is not None
        and len(downstream) == len(labels) == p.n
        and all(len(label) == 2 for label in labels)
        and all(
            type(v) is int and v >= 0 for seq in [*labels, downstream] for v in seq
        ),
        "invalid label coverage inputs",
    )
    cap = max(sum(s) for s in labels)

    def test(x, failures=None):
        box = _box(p, labels, downstream, x, failures)
        if box is None:
            return None
        return _clone(p, box)._admissible(ONE, failures=failures)

    base = _least(cap, lambda x: _box(p, labels, downstream, x))
    result = dict(base=base)
    if p._admissible(ONE) is None:
        result["excluded"] = "incompatible_even_without_label_coverage"
        return result
    x = _least(cap, test)
    _check(x >= base, "label deficit ordering")
    m = test(x)
    _check(m is not None, "no allocation for reported label budget")
    counts = []
    for (t, o), u, s, d in zip(labels, m, p.totals, downstream):
        z = min(d, min(t, u) + min(o, s - u))
        counts.append(
            dict(paired=z, unmatched_labels=t + o - z, unused_downstream=d - z)
        )
    _check(max(v["unmatched_labels"] for v in counts) == x, "coverage witness")
    failures = [] if proofs else None
    _check(not x or test(x - 1, failures) is None, "non-minimal coverage budget")
    result.update(minimum=x, extra=x - base, m=m, match=counts)
    if proofs:
        result["smaller_excluded"] = failures
    return result
