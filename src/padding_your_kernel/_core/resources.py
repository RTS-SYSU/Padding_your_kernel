"""One product order on the already protected read and concentration coordinates."""

from math import gcd

from .index_demand import FIELDS
from .placement import Pressure, compare_budget, placement
from .window_demand import WindowOrder, coverage, largest


MODELS = ("mod", "permutation")


def separated_period(obj):
    """Line lifts only need a common rotation, not identical residues.

    For D use all within-request row differences. For Q add the read union
    in each block. All relevant moduli divide max(K, G_1, ...). Different
    row offsets can only split bands after a lift. See theory.md.
    """
    modulus = max([obj.k] + [h.groups for h in obj.geometries])
    d = modulus
    for shape in obj.shapes:
        if shape:
            r = shape[0][0]
            for t, _ in shape:
                d = gcd(d, t - r)
        if d == 1:
            break
    if d > 1 and obj.reads.has_reads and obj.geometries:
        for _, support, _ in obj.reads.blocks():
            r = support[0][0]
            for t, _, _ in support:
                d = gcd(d, t - r)
                if d == 1:
                    break
            if d == 1:
                break
    return dict(
        modulus=modulus,
        common_divisor=d,
        separated_at=obj.q,
        period_elements=obj.q * (modulus // d),
    )


def _saturated(sets, peak, total):
    """Prove the universal upper curve min(k * peak, total) by a partition.

    Greedy failure proves nothing. The caller falls back to exact coverage.
    All full-sized selected sets must be disjoint up to the final request.
    """
    seen = set()
    for labels in sets:
        if len(labels) == peak and seen.isdisjoint(labels):
            seen.update(labels)
    left = total - len(seen)
    return left == 0 or (0 < left <= peak and any(len(y - seen) == left for y in sets))


def maximal(sets):
    """Only for maximum coverage at *at most* k, never for paired windows.

    Replacing a contained request by a superset, or removing it if that
    superset was already present, cannot decrease the attainable union.
    The order of requests in coverage() is free and influences only cost.
    """
    by_size = {}
    for labels in sets:
        if labels:
            by_size.setdefault(len(labels), []).append(labels)
    bigger = {}
    kept = []
    for size in sorted(by_size, reverse=True):
        start = len(kept)
        for labels in by_size[size]:
            candidates = min((bigger.get(z, ()) for z in labels), key=len)
            if not any(labels < superset for superset in candidates):
                kept.append(labels)
        if size != min(by_size):
            for labels in kept[start:]:
                for z in labels:
                    bigger.setdefault(z, []).append(labels)
    return sorted(kept, key=lambda s: tuple(sorted(s)))


def _extrema(a, b):
    """Cardinality curves are constant beyond their last represented entry."""
    lo = hi = (0, 0, 0, 0)
    for i in range(max(len(a), len(b))):
        x, y = a[min(i, len(a) - 1)], b[min(i, len(b) - 1)]
        if y - x < lo[0]:
            lo = (y - x, i, x, y)
        if y - x > hi[0]:
            hi = (y - x, i, x, y)
    return lo, hi


class Reads(WindowOrder):
    """Reusable exact Q profiles. Capacity is a quantified variable, never a price."""

    def __init__(self, problem):
        super().__init__(problem)
        self.curves = {}
        self.curve_proof = {}
        self.profiles = {}
        self._compared = {}

    def curve(self, pad):
        i = self.obj.index(pad)
        if not self.has_reads:
            return (0,)
        if i not in self.curves:
            total, peak = self.full(i), self.obj.max_read[i]
            if not 0 < peak <= total:
                raise ArithmeticError("invalid read bounds")
            bound = peak == 1 or peak == total
            result = []
            if not bound:
                for entry in self.blocks():
                    # Duplicating a request cannot enlarge an at-most-k union.
                    sets = tuple(dict.fromkeys(y for _, y in self.pairs(entry, i)))
                    if _saturated(sets, peak, total):
                        bound = True
                        break
                    result = largest(result, coverage(maximal(sets)))
            if bound:
                result = [
                    min(k * peak, total) for k in range((total + peak - 1) // peak + 1)
                ]
            if result[1] != peak or result[-1] != total:
                raise ArithmeticError("read cardinality does not match endpoints")
            while len(result) >= 2 and result[-2] == total:
                result.pop()
            self.curves[i] = tuple(result)
            self.curve_proof[i] = "attained_upper" if bound else "exact_union"
        return self.curves[i]

    def _compare_cardinality(self, i):
        if i not in self._metrics:
            old, new = self.full(0), self.full(i)
            if new > old:
                result = dict(method="full", witness_delta=new - old, at="full")
            elif self.obj.allowed(i):
                result = dict(method="common_windows", max_delta=0, at=0)
            else:
                _, (delta, at, x, y) = _extrema(self.curve(0), self.curve(i))
                result = dict(
                    method="all_cardinalities",
                    max_delta=delta,
                    at=at,
                    before=x,
                    after=y,
                )
            self._metrics[i] = dict(result, base_lines=old, candidate_lines=new)
        return self._metrics[i]

    def profile(self, pad, h):
        key = (pad, h)
        if key not in self.profiles:
            self.blocks()
            profile = Pressure.from_spans(
                (self._shape(row, pad) for row in self._supports), h
            )
            if profile.total != self.full(pad):
                raise ArithmeticError("placement changed full coverage")
            self.profiles[key] = profile
        return self.profiles[key]

    def resources(self, p):
        """The two keys used by dev3 guards are maxima across all declarations."""
        if not self.has_reads:
            return None
        if p not in self._placements:
            items = [
                placement(self.profile(0, h), self.profile(p, h))
                for h in self.obj.geometries
            ]
            if len(items) == 1:
                result = items[0]
            else:
                result = dict(per_geometry=items)
                for model in MODELS:
                    result[model] = dict(
                        max_delta=max(
                            (v[model]["max_delta"] for v in items), default=0
                        ),
                        applicable=bool(items),
                    )
            self._placements[p] = result
        return self._placements[p]

    def _budget(self, before, after, idx, model):
        # One witness per direction suffices. No budget weighting or sampling.
        h = self.obj.geometries[idx]
        if before == 0:
            v = self.resources(after)
            if "per_geometry" in v:
                v = v["per_geometry"][idx]
            return v[model]
        return compare_budget(self.profile(before, h), self.profile(after, h), model)

    def same_partition(self, x, y):
        """Whole-line row translations are injective if rows are separated."""
        obj = self.obj
        if obj.index(x) == obj.index(y):
            return True
        if (x - y) % obj.q:
            return False
        pitch = obj.matrix.width + min(x, y)
        return all(
            (obj.base + row * pitch + obj.matrix.width - 1) // obj.q
            < (obj.base + (row + 1) * pitch) // obj.q
            for row in range(min(obj.matrix.rows - 1, obj.q))
        )

    def comparison(self, before, after, *, remember=True):
        """Decide the directed comparison, recording sufficient signed witnesses."""
        key = before, after
        if key not in self._compared:
            lost, won = [], []

            def record(axis, x, y, **where):
                if x != y:
                    (lost if y > x else won).append(
                        dict(axis=axis, before=x, after=y, **where)
                    )

            a, b = self.obj.index_score(before), self.obj.index_score(after)
            record("binary", a[0], b[0])
            for j, (x, y) in enumerate(zip(a[1:], b[1:], strict=True)):
                record("D", x, y, geometry=j // 4, field=FIELDS[j % 4])
            scope = "same_partition" if self.has_reads else "no_reads"
            if self.has_reads and before != after:
                for idx in range(len(self.obj.geometries)):
                    for model in MODELS:
                        for p, q in ((before, after), (after, before)):
                            v = self._budget(p, q, idx, model)
                            if v["max_delta"] > 0:
                                x, y = v["before"], v["after"]
                                if p == after:
                                    x, y = y, x
                                record(
                                    "Q",
                                    x,
                                    y,
                                    geometry=idx,
                                    field=model,
                                    ways=v["ways"],
                                    slice_lines=v["slice_lines"],
                                )
                if not self.same_partition(before, after):
                    first = [self.obj.max_read[self.obj.index(p)] for p in key]
                    full = [self.full(p) for p in key]
                    if lost or first[1] > first[0] or full[1] > full[0]:
                        # A single worsening coordinate disproves this direction.
                        # It gives no license to accept the reverse comparison.
                        scope = "endpoints_only"
                        record("Q", *first, field="cardinality", requests=1)
                        record("Q", *full, field="cardinality", requests="full")
                    else:
                        scope = "exact_extrema"
                        for delta, k, x, y in _extrema(
                            self.curve(before), self.curve(after)
                        ):
                            if delta:
                                record("Q", x, y, field="cardinality", requests=k)
            result = _relation(
                before, after, won, lost, len(self.obj.geometries), scope
            )
            if not remember:
                return result
            self._compared[key] = result
        return self._compared[key]


def _relation(before, after, won, lost, n, scope):
    gains = [x for x in won if x["axis"] != "binary"]
    independent = any("geometry" not in x for x in gains)
    improved = sorted({x["geometry"] for x in gains if "geometry" in x})
    return dict(
        baseline=before,
        candidate=after,
        cardinality_scope=scope,
        nonworse=not lost,
        strict=not lost and bool(gains),
        strict_each_geometry=not lost
        and bool(gains)
        and (independent or len(improved) == n),
        gains=sorted({x["axis"] for x in gains}),
        decrease=won,
        increase=lost,
    )
