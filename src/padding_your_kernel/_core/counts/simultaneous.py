"""One integer miss allocation for every observed response (see simultaneous.md).

Reject only by a necessary condition. A witness describes the projection of
the counts, never a joint reconstruction of a hardware trace.
"""

from fractions import Fraction as F
from itertools import permutations

if __package__:
    from .envelope import Problem, _scale
    from .links import COLUMNS, check
else:
    from envelope import Problem, _scale
    from links import COLUMNS, check

LABELS = ("E", "L", "C", "P")
RULES = ("monotone", "bounded")


def arrangement(n, q, d, extrema, position, points):
    """Exhibit a single admissible histogram. Do not read responses."""
    (a, b), (c, e), (f, g) = extrema
    check(n > 0 and 0 <= position < points and q >= d >= 0, "bad histogram dimensions")
    runs = []

    def put(m, x, y):
        if m:
            runs.append([m, x, y, x - y])

    if n == 1:
        put(1, q, d)
    else:
        inner = n - 2
        step, rem = divmod(d - c - e, inner) if inner else (0, 0)
        # At most two kinds of residual miss bins. Equalizing d minimizes
        # sum max(a,d) by convexity. Fill remaining queries from the left.
        parts = [(inner - rem, step), (rem, step + 1)]
        spare = q - a - b - sum(k * max(a, y) for k, y in parts)
        check(spare >= 0, "negative query slack")
        put(1, a, c)
        put(1, b, e)
        for count, y in parts:
            if not count:
                continue
            x = max(a, y)
            used = min(spare, count * (b - x))
            full, rest = divmod(used, b - x) if b > x else (0, 0)
            put(full, b, y)
            put(int(rest > 0), x + rest, y)
            put(count - full - int(rest > 0), x, y)
            spare -= used
        runs.sort(key=lambda z: z[3])
        top = runs[-1][1:]
        runs[-1][0] -= 1
        old, runs = runs, []
        slot = position % n
        for count, x, y, _ in old:
            if 0 <= slot <= count:
                put(slot, x, y)
                put(1, top[0], top[1])
                put(count - slot, x, y)
                slot = -1
            else:
                put(count, x, y)
                slot -= count
    k, x, y, h = zip(*runs)
    check(
        sum(k) == n
        and min(k) > 0
        and (sum(u * z for u, z in zip(k, x)), min(x), max(x)) == (q, a, b)
        and (sum(u * z for u, z in zip(k, y)), min(y), max(y)) == (d, c, e)
        and 0 <= f <= min(h) <= max(h) <= g,
        "infeasible common instance histogram",
    )
    return runs


def distinct_columns(distributions):
    """Split runs at their joint endpoints. Repeated columns do not affect max."""
    import itertools

    ends = [list(itertools.accumulate(a[0] for a in row)) for row in distributions]
    check(len({q[-1] for q in ends}) == 1, "incompatible counts of instances")
    points = sorted(set().union(*ends))
    return [
        [
            t
            for end in points
            for t in row[next(j for j, b in enumerate(seq) if b >= end)][1:]
        ]
        for row, seq in zip(distributions, ends)
    ]


def req(scales, intervals):
    """A source must supply any growth not supplied by the known columns."""
    wants = {}
    for pair, r in scales.items():
        if r is None:
            continue
        i, j = pair
        for y in intervals.values():
            a, b = y[i][0], y[j][1]
            if a <= b * r:
                continue
            x, z = wants.get(pair, (0, 1))
            if a * z > b * x:
                wants[pair] = (a, b)
    return wants


def allocations(p, need):
    if not need:
        yield [a for a, b in p.bounds]
        return
    if any(i not in p.indices or j not in p.indices for i, j in need):
        return
    seen = set()
    for seq in permutations(p.indices):
        w = p._propagate(seq, need)
        if w is not None and tuple(w) not in seen:
            seen.add(tuple(w))
            yield w


def least_integer(scales, interval):
    """Least nonnegative integer vector inside one set of response intervals."""
    values = [a for a, b in interval]
    if any(a < 0 or a > b for a, b in interval):
        raise ValueError("invalid response interval")
    # Reverse each finite comparison. The propagated lower bound cannot
    # increase along a walk, so a simple path of at most n-1 arcs suffices.
    for _ in range(len(interval) - 1):
        prev = values.copy()
        for (i, j), r in scales.items():
            if r is not None:
                value = -(-(prev[i] * r.denominator) // r.numerator)
                values[j] = max(values[j], value)
                if values[j] > interval[j][1]:
                    return None
        if prev == values:
            break
    check(
        all(r is None or values[i] <= r * values[j] for (i, j), r in scales.items()),
        "inconsistent closure",
    )
    return values


def one(fixed, v, boxes, intervals, ordered, relax=None):
    p = Problem(
        fixed,
        {k: v[k] for k in ("E", "L")},
        bounds=boxes,
        totals=v["M"],
        monotone=ordered,
    )
    scales = p.scales.copy()
    if relax is not None:
        for (i, j), r in scales.items():
            upper = relax[i][j]
            scales[i, j] = None if r is None or upper is None else max(r, F(*upper))
    needs = req(scales, intervals)
    found = False
    for m in allocations(p, needs):
        if relax is not None:
            return dict(status="open")
        found = True
        raw = [list(row) + [u, s - u] for row, u, s in zip(fixed, m, v["M"])]
        ratios = {(i, j): _scale(raw[i], raw[j], ordered) for i, j in scales}
        solved = {k: least_integer(ratios, intervals[k]) for k in LABELS}
        if None not in solved.values():
            return dict(status="witness", m=m, C=solved["C"], P=solved["P"])
    if found:
        return dict(status="open")
    steps = []
    for (i, j), (a, b) in needs.items():
        t, u = boxes[i]
        w, z = boxes[j]
        options = {}
        for name, left, right in (("m", u, w), ("o", v["M"][i] - t, v["M"][j] - z)):
            options[name] = left > right and (ordered or left * b >= right * a)
        steps.append(dict(i=i, j=j, need=[a, b], options=options))
    return dict(status="excluded", blocking=steps)


def solve(v, boxes, spatial, exposure, peak):
    intervals = dict(
        E=[[q, q] for q in v["E"]], L=[[q, q] for q in v["L"]], C=exposure, P=peak
    )
    n = len(exposure)
    check(n in (2, 4) and len(set(v["J"])) == 1, "incompatible observations")
    base = [k for k in COLUMNS["split_L2"] if k not in ("m", "o")]
    use_dram = "DR" in v and "DW" in v
    capacity = spatial.get("instances", 0)
    instances = None
    if capacity:
        edge = spatial["extrema"]
        # The relaxed growth matrix used here is calculated for individual
        # q,d,h columns only. G-M is NOT a fixed column in split_L2.
        instances = [
            arrangement(capacity, v["Q"][i], v["D"][i], edge[i], i, n) for i in range(n)
        ]
    result = {"fixed": base, "responses": intervals, "instances": instances}
    for rule in RULES:
        ordered = rule == "monotone"
        answers = result[rule] = {}
        if capacity:
            cap = [[None] * n for _ in range(n)]
            for i, j in permutations(range(n), 2):
                growth = _scale(
                    [r[1] for r in edge[i]], [r[0] for r in edge[j]], ordered
                )
                cap[i][j] = (
                    None if growth is None else [growth.numerator, growth.denominator]
                )
        for add in (False, True) if use_dram else (False,):
            name = "traffic" if add else "total"
            columns = base + (["DR", "DW"] if add else [])
            known = [[v[k][i] for k in columns] for i in range(n)]
            basic = answers[name] = one(known, v, boxes, intervals, ordered)
            if (
                add
                and answers["total"]["status"] == "witness"
                and basic["status"] != "witness"
            ):
                check(
                    basic["status"] == "open", "adding a column cannot remove a witness"
                )
                basic = answers[name] = dict(answers["total"], ignores_dram=True)
            if not capacity:
                continue
            key = "full" if add else "spatial"
            if basic["status"] == "witness":
                answers[key] = dict(
                    status="witness",
                    ignores_instances=True,
                    **{k: basic[k] for k in ("m", "C", "P")},
                )
                continue
            if add and answers["spatial"]["status"] == "witness":
                answers[key] = dict(answers["spatial"], ignores_dram=True)
                continue
            if instances:
                augmented = [
                    row + z for row, z in zip(known, distinct_columns(instances))
                ]
                proof = one(augmented, v, boxes, intervals, ordered)
                if proof["status"] == "witness":
                    answers[key] = proof
                    continue
            answers[key] = one(known, v, boxes, intervals, ordered, relax=cap)
    for name, test in result["bounded"].items():
        if (
            test["status"] == "witness"
            and result["monotone"][name]["status"] != "witness"
        ):
            check(
                result["monotone"][name]["status"] == "open", "monotonicity is weaker"
            )
            result["monotone"][name] = dict(test, from_bounded=True)
    return result


def enrich(result):
    """Reuse only the original per-order and four-point eligibility."""
    clean = []
    for k in ("forward", "reverse"):
        t = result["orders"].get(k)
        if (
            not t
            or "excluded" in t
            or "C" not in t["exposure"]
            or "peak" not in t.get("peak", {})
            or "split_L2" not in t["models"]
        ):
            continue
        clean.append(t)
        t["simultaneous"] = solve(
            t["values"],
            t["boxes"]["count"],
            t["spatial"],
            t["exposure"]["C"],
            t["peak"]["peak"],
        )
    if not result["comparable"] or len(clean) != 2:
        return
    left, right = clean
    v = {
        k: x + right["values"][k]
        for k, x in left["values"].items()
        if k in right["values"]
    }
    if len(set(v["J"])) != 1:
        return
    top = result["joint"]
    bounds = left["boxes"]["count"] + right["boxes"]["count"]
    C = left["exposure"]["C"] + right["exposure"]["C"]
    P = left["peak"]["peak"] + right["peak"]["peak"]
    top["simultaneous"] = solve(v, bounds, top["spatial"], C, P)
