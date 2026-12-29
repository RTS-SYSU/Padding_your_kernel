"""L2 per-instance sensitivity from extrema, held-out instance and totals.

No topology, latency, model fitting or permutation identity is inferred.
"""

from fractions import Fraction as F
from itertools import product

if __package__:
    from .envelope import Problem, _scale, ONE
else:
    from envelope import Problem, _scale, ONE


def _check(ok, message):
    if not ok:
        raise ValueError(message)


def _roles(pair):
    a, b = pair
    yield (a, a)
    if b > a + 1:
        yield (a + 1, b - 1)
    if a != b:
        yield (b, b)


def _range(pair, role, first, last):
    a, b = pair
    lo, hi = a, b
    if first and role[0] != a:
        hi = a
    if last and role[1] != b:
        lo = b
    return lo, hi


def _admissible(n, Q, D, reads, misses, r, s):
    a, b = r
    c, e = s
    if n == 1:
        if reads[0] == reads[1] == Q and misses[0] == misses[1] == D and Q >= D:
            return Q - D, Q - D
        return None
    # Among the remaining n-1 cells only the first/last positions may have
    # forced extrema. A single remaining cell may be both.
    positions = (
        [(1, True, True)]
        if n == 2
        else [(1, True, False), (n - 3, False, False), (1, False, True)]
    )
    limit = Q - D
    q_slack = d_slack = 0
    for k, first, last in positions:
        if not k:
            continue
        q0, q1 = _range(reads, r, first, last)
        d0, d1 = _range(misses, s, first, last)
        if q0 > q1 or d0 > d1 or d0 > q1:
            return None
        # Update the residual sums; intersect only after adding all bins.
        Q -= k * q1
        D -= k * d0
        limit -= k * max(0, q0 - d1)
        q_slack += k * (q1 - max(q0, d0))
        d_slack += k * (min(d1, q1) - d0)
    a, b = max(a, Q), min(b, Q + q_slack)
    c, e = max(c, D - d_slack), min(e, D)
    lo, hi = max(0, a - e), min(limit, b - c)
    if a <= b and c <= e and lo <= hi:
        return lo, hi
    return None


def hit_bounds(n, Q, D, reads, misses):
    """Sharp range endpoints for q_i-d_i under all six integer summaries."""
    _check(
        len(reads) == len(misses) == 2
        and all(type(z) is int and z >= 0 for z in (n, Q, D, *reads, *misses))
        and n
        and reads[0] <= reads[1]
        and misses[0] <= misses[1]
        and Q >= D,
        "invalid L2 summaries",
    )
    ranges = []
    for r, s in product(_roles(reads), _roles(misses)):
        t = _admissible(n, Q, D, reads, misses, r, s)
        if t is not None:
            ranges.append(t)
    _check(ranges, "incompatible L2 instance summaries")
    return [min(t[0] for t in ranges), max(t[1] for t in ranges)]


def extract(row, values):
    service = row.get("service") or {}
    observed = service.get("distribution") or {}
    fields = ("instances", "read_bounds", "miss_bounds", "read", "miss")
    if not all(observed.get(k) for k in fields):
        return dict(
            excluded=service.get("reason")
            if "error" in service
            else "missing_instance_data"
        )
    _check(
        observed["read"] == values.get("Q") and observed["miss"] == values.get("D"),
        "per-instance totals do not match",
    )
    n = observed["instances"]
    records = []
    for i in range(2):
        q, d = observed["read_bounds"][i], observed["miss_bounds"][i]
        h = hit_bounds(n, values["Q"][i], values["D"][i], q, d)
        records.append([q, d, h])
    delta = [records[1][2][0] - records[0][2][1], records[1][2][1] - records[0][2][0]]
    return dict(
        instances=n,
        extrema=records,
        delta_hits=delta,
        old_delta=observed["hit_delta_per_instance"],
    )


def _frac(r):
    return None if r is None else [r.numerator, r.denominator]


def _combine(*items):
    return None if None in items else max(items)


def _growth(extrema, i, j, order):
    return _scale([x[1] for x in extrema[i]], [x[0] for x in extrema[j]], order)


def _test(v, measured, spatial, order, exposure):
    n = len(v["J"])
    xx = [[v[k][i] for k in measured] for i in range(n)]
    p = Problem(xx, {"E": v["E"], "L": v["L"]}, monotone=order)
    c = ONE
    result = {"growth": [[None] * n for _ in range(n)]}
    for (i, j), fixed in p.scales.items():
        ratio = _combine(fixed, spatial[i, j])
        result["growth"][i][j] = _frac(ratio)
        if exposure and "C" in exposure and v["E"][i] > v["E"][j]:
            hi, lo = exposure["C"][i][0], exposure["C"][j][1]
            excess = 0 if ratio is None else max(0, hi - ratio * lo)
            result["all_long"] = dict(high=i, growth=_frac(ratio), beyond=_frac(excess))
        if ratio is None:
            continue
        for key, y in p.ys.items():
            if y[i] and ratio * y[j] < c * y[i]:
                c = ratio * y[j] / y[i]
                result["limiting"] = dict(
                    high=i, low=j, response=key, growth=_frac(ratio)
                )
    result["gap_lower"] = _frac(1 - c)
    return result


def _needed(v, cols, bounds, spatial, order):
    """Per-comparison necessary sources after allowing measured instance skew."""
    n = len(v["M"])
    fixed = [[v[k][i] for k in cols if k not in ("o", "m")] for i in range(n)]
    p = Problem(
        fixed, {"E": v["E"], "L": v["L"]}, bounds=bounds, totals=v["M"], monotone=order
    )
    output = []
    for (i, j), r in p.scales.items():
        known = _combine(r, spatial[i, j])
        need = [y for y in p.ys.values() if known is not None and y[i] > known * y[j]]
        if not need:
            continue
        options = []
        top = dict(
            m=(bounds[i][1], bounds[j][0]),
            o=(v["M"][i] - bounds[i][0], v["M"][j] - bounds[j][1]),
        )
        for source, (a, b) in top.items():
            t = _scale([a], [b], order)
            if t is None or all(y[i] <= t * y[j] for y in need):
                options.append(source)
        output.append(dict(high=i, low=j, options=options))
    return output


def assess(data, values, boxes, columns, aggregate, exposure=None):
    """Only lower bounds: different comparisons may have different rearrangements."""
    if "excluded" in data:
        return data
    extrema = data["extrema"]
    n = len(extrema)
    _check(n == len(values["J"]), "spatial data mismatch")
    result = dict(data)
    for label, order in (("monotone", True), ("bounded", False)):
        growth = {
            (i, j): _growth(extrema, i, j, order)
            for i, j in product(range(n), repeat=2)
            if i != j
        }
        results = result[label] = {}
        for group in ("hits", "traffic"):
            if group not in aggregate:
                continue
            test = results[group] = _test(
                values, columns[group], growth, order, exposure
            )
            baseline = aggregate[group][label]
            _check(F(*test["gap_lower"]) <= F(*baseline["gap"]), "spatial relaxation")
            if "all_long" in test:
                _check(
                    F(*test["all_long"]["beyond"])
                    <= F(*baseline["all_long"]["beyond"]),
                    "all-long relaxation",
                )
        for name, bound in boxes.items():
            key = "split_L2" if name == "count" else "first_split_L2"
            if key in aggregate:
                results[key] = _needed(
                    values, columns["split_L2"], bound, growth, order
                )
    return result


def merge(left, right):
    if "excluded" in left or "excluded" in right:
        return dict(excluded="missing_instance_data")
    if left["instances"] != right["instances"]:
        return dict(excluded="instance_count_mismatch")
    return dict(instances=left["instances"], extrema=left["extrema"] + right["extrema"])
