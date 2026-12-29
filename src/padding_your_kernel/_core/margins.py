"""Exact loss of requiring common responses across layouts, orders or counters.

Only measured columns enter. Integer miss allocations are shared by all responses.
Unobserved response intervals are integer domains, not fractional measurements.
"""

from fractions import Fraction as F
from itertools import combinations

from .counts.envelope import Problem, _scale
from .counts.links import COLUMNS
from .counts.routes import sources


def pair(v):
    return [v.numerator, v.denominator]


def epsilon(gap):
    return gap / (2 - gap)


class _Box(Problem):
    """Real relaxation of response intervals. The m allocation remains integral."""

    def __init__(self, fixed, intervals, bounds, totals, monotone):
        self.lower = {k: [a for a, _ in x] for k, x in intervals.items()}
        upper = {k: [b for _, b in x] for k, x in intervals.items()}
        if any(
            type(a) is not int or not 0 <= a <= b
            for x in intervals.values()
            for a, b in x
        ):
            raise ValueError("invalid response interval")
        super().__init__(fixed, upper, bounds=bounds, totals=totals, monotone=monotone)

    def _requirements(self, q, strict):
        wants = {}
        for ij, r in self.scales.items():
            if r is None:
                continue
            i, j = ij
            for k, low in self.lower.items():
                if not low[i]:
                    continue
                a, b = q.numerator * low[i], q.denominator * self.ys[k][j]
                diff = a * r.denominator - b * r.numerator
                if diff > 0 or strict and diff == 0:
                    x, z = wants.get(ij, (0, 1))
                    if ij not in wants or a * z > b * x:
                        wants[ij] = (a, b)
        return wants

    def ratios(self, m):
        raw = [list(r) for r in self.fixed]
        if self.bounds is not None:
            for i, r in enumerate(raw):
                r.append(m[i])
                if self.totals is not None:
                    r.append(self.totals[i] - m[i])
        return {(i, j): _scale(raw[i], raw[j], self.monotone) for i, j in self.scales}

    def _scores(self, m):
        ratios = self.ratios(m)
        c, tight = F(1), []
        for k, low in self.lower.items():
            for (i, j), r in ratios.items():
                if r is None or not low[i]:
                    continue
                value = r * self.ys[k][j] / low[i]
                if value < c:
                    c, tight = value, []
                if c == value and c < 1:
                    tight.append(dict(response=k, high=i, low=j, growth=pair(r)))
        return c, tight, {}


def _integer(values, ratios, c):
    """Least integral y with c*y_i <= r_ij*y_j. A simple path suffices."""
    x = [a for a, _ in values]
    for _ in range(len(x) - 1):
        old = x.copy()
        for (i, j), r in ratios.items():
            if r is not None:
                q = c * old[i] / r
                x[j] = max(x[j], -(-q.numerator // q.denominator))
        if x == old:
            break
    if any(y > b for y, (_, b) in zip(x, values, strict=True)):
        return None
    if any(r is not None and c * x[i] > r * x[j] for (i, j), r in ratios.items()):
        raise ArithmeticError("integer closure did not converge")
    return x


def _cut(values, ratios, c):
    # The real lower closure with direct pair scales is exact by transitivity.
    low = [F(a) for a, _ in values]
    for (i, j), r in ratios.items():
        if r is not None:
            low[j] = max(low[j], c * values[i][0] / r)
    for j, x in enumerate(low):
        a, b = values[j]
        if x.denominator > 1 and a < x < b:
            return j, int(x)
    raise ArithmeticError("no fractional witness for a failed integral closure")


def solve(fixed, intervals, *, bounds=None, totals=None, monotone=False):
    """Exact optimum. Split only a fractional interval that blocks certification."""
    points = all(a == b for seq in intervals.values() for a, b in seq)
    if points:
        p = Problem(
            fixed,
            {k: [a for a, _ in v] for k, v in intervals.items()},
            bounds=bounds,
            totals=totals,
            monotone=monotone,
        )
        result = p.solve()
        if totals is not None and result["compatible"]:
            result["necessary_sources"] = sources(p)
        return dict(result, nodes=1)
    todo = [intervals]
    winner, count, best = None, 0, F(2)
    while todo:
        boxes = todo.pop()
        model = _Box(fixed, boxes, bounds, totals, monotone)
        count += 1
        relaxed = model.solve()
        gap = F(*relaxed["gap"])
        if gap >= best:
            continue
        ratios = model.ratios(relaxed.get("m", []))
        solution = {}
        for k, seq in boxes.items():
            y = _integer(seq, ratios, 1 - gap)
            if y is not None:
                solution[k] = y
                continue
            j, cut = _cut(seq, ratios, 1 - gap)
            a, b = seq[j]
            for part in ([cut + 1, b], [a, cut]):
                child = list(seq)
                child[j] = part
                todo.append({**boxes, k: child})
            break
        else:
            best = gap
            winner = dict(relaxed, integer_responses=solution)
            if not best:
                break
    if winner is None:
        raise ArithmeticError("zero coverage should always be attainable")
    return dict(winner, nodes=count)


POINTS = ["forward_0", "forward_p", "reverse_0", "reverse_p"]
PAIR_INDICES = {
    "fixed_zero": (0, 2),
    "fixed_pad": (1, 3),
    "forward": (0, 1),
    "reverse": (2, 3),
}
MODELS = {
    k: COLUMNS[k] for k in ("requests", "L1", "hits", "traffic", "split", "split_L2")
}
MODELS["split_traffic"] = [*COLUMNS["split_L2"], "DR", "DW"]


def window(lo, hi):
    """All symmetric tolerances for which separate fits survive and a joint fit fails."""
    if lo > hi:
        raise ArithmeticError("nested model has reversed bounds")
    return dict(
        separate=pair(lo),
        joint=pair(hi),
        extra=pair(hi - lo),
        half_open_interval=[pair(lo), pair(hi)] if lo < hi else None,
    )


def test_model(values, miss, responses, model, monotone):
    columns = MODELS[model]
    split = "m" in columns
    n = len(values["E"])
    if n not in (2, 4):
        raise ValueError("one or two orders required")
    fixed = [[values[k][i] for k in columns if k not in ("m", "o")] for i in range(n)]
    cache = {}

    def fit(indices, labels=tuple(responses)):
        key = (indices, labels)
        if key not in cache:

            def sub(seq):
                return [seq[i] for i in indices]

            fit_result = solve(
                sub(fixed),
                {k: sub(responses[k]) for k in labels},
                bounds=sub(miss) if split else None,
                totals=sub(values["M"]) if split else None,
                monotone=monotone,
            )
            cache[key] = fit_result
        return cache[key]

    def tol(indices, labels=tuple(responses)):
        return epsilon(F(*fit(indices, labels)["gap"]))

    all_i = tuple(range(n))
    full = fit(all_i)
    high = tol(all_i)
    out = dict(columns=columns, result=full, epsilon=pair(high))
    if split and high and any(a != b for a, b in miss):
        independent = {k: tol(all_i, (k,)) for k in responses}
        out["common_allocation"] = window(max(independent.values()), high)
        out["single_response"] = {k: pair(x) for k, x in independent.items()}
    if n == 2:
        return out
    eps = {key: tol(ix) for key, ix in PAIR_INDICES.items()}
    same = max(eps["fixed_zero"], eps["fixed_pad"])
    out["layout"] = window(same, high)
    out["order"] = window(max(eps["forward"], eps["reverse"]), high)
    out["pair_epsilon"] = {k: pair(x) for k, x in eps.items()}
    # Compute the smallest subset that already needs more than the fixed-layout floor.
    if high > same:
        for size in (2, 3, 4):
            examples = []
            for ix in combinations(all_i, size):
                e = tol(ix)
                if e > same:
                    examples.append(dict(points=list(ix), epsilon=pair(e)))
            if examples:
                out["minimum_contrasts"] = examples
                break
    return out


def analyze(values, miss=None, *, exposure=None, peak=None):
    """Use exactly the same columns, exclusions and endpoints across each partition."""
    n = len(values["E"])
    if n not in (2, 4):
        raise ValueError("one or two orders required")
    exact = {k: [[x, x] for x in values[k]] for k in ("E", "L")}
    intervals = dict(exact)
    if len(set(values["J"])) == 1:
        if exposure is not None:
            intervals["C"] = exposure
        if peak is not None:
            intervals["P"] = peak
    out = {}
    for name, columns in MODELS.items():
        if any(k not in values for k in columns if k not in ("m", "o")):
            continue
        if "m" in columns and miss is None:
            continue
        variants = [(name, exact)]
        if name in ("split_L2", "split_traffic") and len(intervals) > len(exact):
            variants.append((name + "_" + "".join(intervals), intervals))
        for label, responses in variants:
            modes = out[label] = {}
            for rule in ("monotone", "bounded"):
                modes[rule] = test_model(
                    values, miss, responses, name, rule == "monotone"
                )
            if F(*modes["monotone"]["epsilon"]) > F(*modes["bounded"]["epsilon"]):
                raise ArithmeticError("weaker assumption costs more")
    return out


def necessary_increments(models):
    """Compare only nested lists of input columns, holding the observations fixed."""
    result = []
    for stem in (
        ("requests", "L1", "hits", "traffic"),
        ("split", "split_L2", "split_traffic"),
    ):
        for before, after in zip(stem, stem[1:]):
            for left in models:
                if left != before and not left.startswith(before + "_EL"):
                    continue
                right = after + left[len(before) :]
                if right not in models:
                    continue
                for rule, small in models[left].items():
                    big = models[right][rule]
                    if not set(small["columns"]).issubset(big["columns"]):
                        raise ArithmeticError("expected a nested column family")
                    lo, hi = F(*big["epsilon"]), F(*small["epsilon"])
                    if lo > hi:
                        raise ArithmeticError("adding a measured column made fit worse")
                    if lo < hi:
                        result.append(
                            dict(
                                before=left,
                                after=right,
                                rule=rule,
                                required_from=sorted(
                                    set(big["columns"]) - set(small["columns"])
                                ),
                                half_open_interval=[pair(lo), pair(hi)],
                            )
                        )
    return result
