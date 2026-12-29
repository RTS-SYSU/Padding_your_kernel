"""Peak load over unordered sets of requests of a physical warp.

A row of the incidence matrix is one logical request. Its entries count
distinct sectors by position within a line. Identical rows retain multiplicity.
"""

from collections import Counter, defaultdict
from itertools import combinations

from .index_demand import data, no_worse
from .read_positions import refines



class Envelope:
    """Column histograms, ending linear prefix r and starting constant suffix s."""

    def __init__(self, rows):
        self.n = sum(rows.values())
        columns = defaultdict(Counter)
        for positions, copies in rows.items():
            for j, demand in Counter(positions).items():
                columns[j][demand] += copies
        self.columns = [sorted(hist.items(), reverse=True) for hist in columns.values()]
        self.peak = max((col[0][0] for col in self.columns), default=0)
        self.r = max((h[self.peak] for h in columns.values()), default=0)
        total = {j: sum(x * n for x, n in hist.items()) for j, hist in columns.items()}
        self.full = max(total.values(), default=0)
        self.s = min((columns[j].total() for j in total if total[j] == self.full), default=0)

    def __call__(self, k):
        if k <= self.r:
            return k * self.peak
        if k >= self.s:
            return self.full
        best = 0
        for column in self.columns:
            value, need = 0, k
            for load, count in column:
                take = min(count, need)
                value += load * take
                need -= take
                if not need:
                    break
            best = max(best, value)
        return best

    def knots(self, lo, hi):
        """Integer neighbors of possible slope changes of the upper envelope."""
        lines = set()
        for column in self.columns:
            x = y = 0
            for slope, length in column + [(0, self.n)]:
                if x >= hi:
                    break
                if x + length > lo:
                    lines.add((slope, y - slope * x))
                    if x > lo:
                        yield x
                x += length
                y += length * slope
        # Extending segments may add harmless points. Use floor division even
        # for negative slopes of the difference; never round a float.
        for (m, c), (n, d) in combinations(lines, 2):
            if m != n:
                k = (d - c) // (m - n)
                if lo <= k < hi:
                    yield k
                    yield k + 1


def comparison(before, after):
    """Exact original order. The largest positive gap is attained in [r,s]."""
    if before == after:
        return True, None
    a, b = Envelope(before), Envelope(after)
    if a.n != b.n:
        raise ValueError("unmatched request counts")
    if b.peak > a.peak or b.full > a.full:
        return False, None
    first = 1 if b.peak < a.peak else b.r + 1 if b.r < a.r else None
    gap, at = 0, None
    points = {a.r, a.s}
    if a.r < a.s:
        points.update(a.knots(a.r, a.s), b.knots(a.r, a.s))
    prev = a.r - 1
    for k in sorted(points):
        delta = a(k) - b(k)
        if delta < 0:
            return False, None
        if delta > gap:
            gap, at = delta, k
            # Between adjacent probes the gap is affine. If the left value
            # was zero, strict improvement begins one integer after it.
            first = first or prev + 1
        prev = k
    if at is None:
        return True, None
    return True, dict(
        requests=a.n,
        first=first,
        at=at,
        peaks=[a(at), b(at)],
        single=[a.peak, b.peak],
        all_requests=[a.full, b.full],
    )


def images(signature, p, u, q):
    """H's common-mask test with both comparators equal to pad0."""
    old = [a // u for a, _ in signature]
    new = [(a + row * p) % q // u for a, row in signature]
    if not refines(old, old, new, q // u):
        return None
    return tuple(sorted(old)), tuple(sorted(new))


def position_change(streams, p, u, q):
    """Per-warp and direction curves, plus peak sums for a possible paid change."""
    first = None
    original = 0
    loads = Counter()
    for (w, d), patterns in sorted(streams.items()):
        before, after = Counter(), Counter()
        for signature, copies in patterns.items():
            result = images(signature, p, u, q)
            if result is None:
                return None
            x, y = result
            before[x] += copies
            after[y] += copies
        ok, witness = comparison(before, after)
        if not ok:
            return None
        if witness is not None and first is None:
            first = dict(warp=w, direction=d, **witness)
        original += sum(max(Counter(x).values()) * n for x, n in before.items())
        for y, n in after.items():
            loads[max(Counter(y).values()), len(y)] += n
    return first, original, loads


def placement_proof(obj, p, limit):
    if not obj.reads.has_reads:
        return dict(method="no_reads")
    # For any shared budget: J_new <= N_new and J_old >= N_old - total slots.
    cap = obj.hardware.groups * obj.hardware.ways
    a, b = obj.reads.full(0), obj.reads.full(p)
    upper = b - max(0, a - cap)
    if upper <= limit:
        return dict(method="capacity_bound", full=[a, b], slots=cap, upper=upper)
    tests = obj.reads.resources(p)
    result = {name: tests[name]["max_delta"] for name in ("mod", "permutation")}
    if max(result.values()) > limit:
        return None
    return dict(method="envelope", full=[a, b], **result)


def position_proofs(obj, eligible):
    found = {}
    failed = Counter()
    old = obj.index_score(0)
    for i, info in eligible.items():
        limit = info["allowance_lines"]
        for p in obj.lifts(i):
            current = obj.index_score(p)
            protected = no_worse(current, old)
            if not protected:
                failed["reference_D"] += 1
                continue
            price = None
            if limit:
                price = info["separation"]
                if price["margin"] <= 0:
                    failed["separation"] += 1
                    continue
            placement = placement_proof(obj, p, limit)
            if placement is None:
                failed["placement"] += 1
                continue
            found[p] = dict(
                gain="position",
                allowance_lines=limit,
                strict=info["strict"],
                D=data(current),
                D_protected=protected,
                separation=price,
                placement=placement,
            )
    report = dict(
        indices=sorted(eligible),
        rejected=dict(failed),
        eligible=sorted(found),
    )
    return report, found
