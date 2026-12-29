"""Conditional count hypotheses for two layouts of the same work.

A shared latent target-miss count must work for both responses. The integer
interval projection also returns witnesses and lower bounds on the change
at other operands. No timing or selected padding enters this module.
"""

from itertools import product


def covers(pair, high, ratio):
    a, b = ratio
    return pair[high] > 0 and pair[high] * b >= pair[1 - high] * a


def necessary(background, outcomes):
    requirements = {}
    for y in outcomes:
        if y[0] == y[1]:
            continue
        h = int(y[1] > y[0])
        a, b = y[h], y[1 - h]
        if any(covers(z, h, (a, b)) for z in background):
            continue
        u, v = requirements.get(h, (0, 1))
        if a * v > u * b:
            requirements[h] = (a, b)
    return requirements


def merged(intervals):
    result = []
    for lo, hi in sorted(intervals):
        if result and lo <= result[-1][1] + 1:
            result[-1][1] = max(result[-1][1], hi)
        else:
            result.append([lo, hi])
    return result


def ceil_div(x, y):
    if y <= 0:
        raise ArithmeticError("expected strict growth")
    return -((-x) // y)


def domain(misses, box, h, need_t, need_o):
    """One orientation. Local d = m_high - m_low. Empty or an integer suffix."""
    low = 1 - h
    ml, mh = misses[low], misses[h]
    (low_min, low_max), (a, b) = box[low], box[h]

    def interval(d):
        lower = max(low_min, a - d)
        upper = min(low_max, b - d)
        if need_t is not None:
            y, z = need_t
            lower = max(lower, 1 - d)
            upper = min(upper, z * d // (y - z))
        if need_o is not None:
            y, z = need_o
            lower = max(lower, ceil_div(y * (mh - d) - z * ml, y - z))
            upper = min(upper, ml - 1)
        if lower <= upper:
            return lower, upper
        return None

    left, right = a - low_max, b - low_min
    if interval(right) is None:
        return None
    end = right
    while left < right:
        mid = (left + right) // 2
        if interval(mid) is None:
            left = mid + 1
        else:
            right = mid
    if interval(left) is None or interval(left - 1) is not None:
        raise ArithmeticError("nonminimal endpoint of the miss difference")

    def point(delta):
        d = delta if h else -delta
        x = interval(d)[0]
        return [x, x + d] if h else [x + d, x]

    return ((left, end) if h else (-end, -left)), point


def solve(misses, box, needs, sources):
    """Exact union over source assignments. No cost fitting or numerical tolerances."""
    for (lo, hi), m in zip(box, misses, strict=True):
        if not 0 <= lo <= hi <= m:
            raise ValueError("invalid miss interval")
    parts = []
    for assignment in product(sources, repeat=len(needs)):
        if len(set(assignment)) != len(assignment):
            continue
        owners = dict(zip(assignment, needs, strict=True))
        h = owners.get("T", 1 - owners.get("O", 0))
        req = {source: needs[index] for source, index in owners.items()}
        piece = domain(misses, box, h, req.get("T"), req.get("O"))
        if piece is not None:
            parts.append(piece)

    regions = merged(limits for limits, _ in parts)
    out = dict(compatible=bool(regions), delta_m=regions)
    if not regions:
        return out

    def witness(d):
        x = next(f(d) for (lo, hi), f in parts if lo <= d <= hi)
        y = [m - t for m, t in zip(misses, x, strict=True)]
        if (
            x[1] - x[0] != d
            or not all(lo <= z <= hi for (lo, hi), z in zip(box, x, strict=True))
            or not all(
                any(covers({"T": x, "O": y}[s], i, r) for s in sources)
                for i, r in needs.items()
            )
        ):
            raise ArithmeticError("inconsistent miss allocation")
        return dict(target=x, other=y)

    delta = misses[1] - misses[0]
    best = min(
        (max(lo, min(hi, delta)) for lo, hi in regions),
        key=lambda d: (abs(d - delta), d),
    )
    samples = {"minimum_other_change": witness(best)}
    for name, d in [("negative", regions[0][0]), ("positive", regions[-1][1])]:
        if (name == "negative" and d < 0) or (name == "positive" and d > 0):
            samples[name] = witness(d)
    if any(lo <= 0 <= hi for lo, hi in regions):
        samples["unchanged"] = witness(0)
    return dict(out, minimum_other_change=abs(delta - best), witnesses=samples)


MODELS = ("base", "total", "target", "other", "split")


def _columns(model, misses, target):
    inputs = {}
    if model == "total":
        inputs["M"] = misses
    if model in ("target", "split"):
        inputs["m"] = target
    if model in ("other", "split"):
        inputs["M-m"] = tuple(m - t for m, t in zip(misses, target, strict=True))
    return inputs


def _certificate(y, base, extra, relaxation):
    """Return one supporting column, or a replayable upper bound on every column."""
    if y[0] == y[1]:
        return dict(ok=True, column="constant")
    h = int(y[1] > y[0])
    # Fixed nonnegative background and nonincreasing average miss response.
    # Changed assumptions affect only the named columns.
    best = {}
    for name, z in {**base, **extra}.items():
        if relaxation == "all" or (relaxation == "miss" and name in extra):
            kind, score = "increase", z[h] - z[1 - h]
            ok = score > 0
        else:
            if not z[h]:
                continue
            kind, score = "cross_product", z[h] * y[1 - h] - z[1 - h] * y[h]
            ok = score >= 0
        if ok:
            return dict(ok=True, column=name, test=kind, margin=score)
        if kind not in best or score > best[kind][0]:
            best[kind] = [score, name]
    return dict(ok=False, best_failed=best)


def _corners(base, responses, misses, box, model, relaxation="original"):
    """Two opposite corners suffice for existence under all three assumptions.

    A source can improve in only one strict direction. Push its high observation
    up and its low observation down. Any required opposite change in the other
    source improves at that same corner, since the total misses are fixed.
    """
    (a, b), (c, d) = box
    for pair in dict.fromkeys(((a, d), (b, c))):
        extra = _columns(model, misses, pair)
        checks = {
            k: _certificate(y, base, extra, relaxation) for k, y in responses.items()
        }
        yield dict(target=list(pair), **checks)


def _valid(row):
    return row["E"]["ok"] and row["L"]["ok"]


def _joint(base, responses, misses, box, model, relaxation="original"):
    return any(map(_valid, _corners(base, responses, misses, box, model, relaxation)))


def models(base, responses, misses, box, kinds=MODELS):
    """Two independent derivations check existence. Only the projection gives all deltas."""
    result = {}
    for model in kinds:
        if model not in MODELS:
            raise ValueError("unknown miss-source hypothesis")
        traces = list(_corners(base, responses, misses, box, model))
        one = {k: any(row[k]["ok"] for row in traces) for k in ("E", "L")}
        joint = any(map(_valid, traces))
        relaxed = _joint(base, responses, misses, box, model, "miss")
        monotone = _joint(base, responses, misses, box, model, "all")
        sources = {"target": "T", "other": "O", "split": "TO"}.get(model, "")
        background = list(base.values()) + ([misses] if model == "total" else [])
        needs = necessary(background, responses.values())
        exact = solve(misses, box, needs, sources)
        if exact.pop("compatible") != joint or not joint <= relaxed <= monotone:
            raise ArithmeticError("inconsistent joint miss projection")
        result[model] = dict(
            **one,
            separate=all(one.values()),
            joint=joint,
            miss_monotone=relaxed,
            all_monotone=monotone,
            excluded_only_jointly=not joint and all(one.values()),
            corners=traces,
            **exact,
        )
    return result


def first_box(count_box, misses, first, extra=0):
    """Both first-hit deficits share a budget within each layout."""
    out = []
    for (a, b), m, (t, o, k) in zip(count_box, misses, first, strict=True):
        capacity = k + extra
        lo, hi = max(a, t - capacity), min(b, m - o + capacity)
        if lo > hi or t + o > m + capacity:
            return None
        out.append([lo, hi])
    return out


def extra_hits(base, responses, misses, box, first, model):
    """Least uniform extra first-hit budget per layout, or impossible even by counts."""
    if not _joint(base, responses, misses, box, model):
        return None
    left = 0
    # At right, both first-hit constraints are redundant for every point.
    right = max(
        max(0, t + o - m - k, t - k - a, b - m + o - k)
        for (a, b), m, (t, o, k) in zip(box, misses, first, strict=True)
    )
    while left < right:
        mid = (left + right) // 2
        trial = first_box(box, misses, first, mid)
        if trial is not None and _joint(base, responses, misses, trial, model):
            right = mid
        else:
            left = mid + 1
    return left


def whole_models(base, responses, misses):
    """Whole-kernel model without asserting any target count or miss split."""
    out = {}
    for key, extra in (("base", {}), ("total", {"M": misses})):
        proofs = {
            k: _certificate(y, base, extra, "original") for k, y in responses.items()
        }
        out[key] = dict(
            joint=all(proof["ok"] for proof in proofs.values()),
            all_monotone=all(
                _certificate(y, base, extra, "all")["ok"] for y in responses.values()
            ),
            responses=proofs,
        )
    return out
