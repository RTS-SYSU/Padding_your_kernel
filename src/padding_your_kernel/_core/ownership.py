"""Column loads of the CTA-by-write-unit incidence matrix.

CTA IDs are physical launch indices. Merging representatives would remove the
very ownership distinctions being checked.
"""

from collections import Counter, defaultdict
from itertools import pairwise

from .access_input import MaskedLaunch
from .index_demand import data, no_worse
from .incidence import original, request_growth


def _rows(obj):
    """Emit a support per CTA family and one translation per actual owner."""
    if isinstance(obj.launch, MaskedLaunch):
        for family, (_, _, requests) in zip(
            obj.masked_families, obj.masked_incidence, strict=True
        ):
            rows = defaultdict(set)
            for _, op in requests:
                if op.kind == "st":
                    for pt in op.coords:
                        if pt is not None:
                            rows[pt[0]].add(pt[1])
            yield rows, family.translations()
        return
    for _, requests in original(obj.launch):
        rows = defaultdict(set)
        for kind, points, count, (dr, dc) in requests:
            if kind == "st":
                for i in range(count if dr or dc else 1):
                    for r, c in points:
                        rows[r + i * dr].add(c + i * dc)
        yield rows, [(0, 0)]


def writes(obj):
    """Consecutive written words of one owner form a closed row interval.

    The origin of every translated member differs by a multiple of q in
    each coordinate. Its row-safety test is identical. Its physical owner
    must still be kept separately for collisions with adjacent intervals.
    """
    spans, shapes, owner, q = [], set(), 0, obj.q
    for rows, shifts in _rows(obj):
        footprint = []
        for r, cols in rows.items():
            ordered = sorted(cols)
            origin = ordered[0] // q * q
            shapes.add((r % q, tuple(c - origin for c in ordered)))
            start = last = ordered[0]
            for c in ordered[1:]:
                if c != last + 1:
                    footprint.append((r, start, last))
                    start = c
                last = c
            footprint.append((r, start, last))
        for dr, dc in shifts:
            spans.extend((r + dr, a + dc, b + dc, owner) for r, a, b in footprint)
            owner += 1
    spans.sort()
    if any(r == s and c <= b for (r, _, b, _), (s, c, _, _) in pairwise(spans)):
        # Intervals in one owner were already made disjoint.
        return None
    return spans, sorted(shapes)


def ownership(spans, base, pitch, unit):
    """Sweep disjoint spans. Only the last unit can meet a subsequent span."""
    total = shared = extra = peak = 0
    last, owners = None, set()
    for r, start, end, owner in spans:
        offset = base + r * pitch
        lo, hi = (offset + start) // unit, (offset + end) // unit
        if lo != last:
            total += 1
            owners = {owner}
            peak = max(peak, 1)
        elif owner not in owners:
            shared += len(owners) == 1
            extra += 1
            owners.add(owner)
            peak = max(peak, len(owners))
        if hi > lo:
            total += hi - lo
            owners = {owner}
        last = hi
    return dict(units=total, shared=shared, extra_owners=extra, peak=peak)


def isolated_indices(spans, base, width, q, indices):
    """Owner changes in row-major order are the only possible obstructions."""
    cuts = set()
    for (r, _, c, a), (s, d, _, b) in pairwise(spans):
        if a == b:
            continue
        gap = (s - r) * width + d - c
        if gap < q:
            cuts.add(((base + r * width + c) % q, r % q, gap, s - r))
    # A gap at least one line can never shrink with nonnegative padding.
    eligible = [
        i
        for i in indices
        if all((x + r * i) % q + gap + dr * i >= q for x, r, gap, dr in cuts)
    ]
    return eligible, len(cuts)


def row_safety(shapes, base, width, p, units):
    """Number of touched units in every (actual CTA, logical row) must not grow."""
    changes = Counter()
    for r, cols in shapes:
        for unit in units:
            before, after = (
                len({(base + r * pitch + c) // unit for c in cols})
                for pitch in (width, width + p)
            )
            if after > before:
                return None
            changes[str(unit)] += after < before
    return dict(changes)


def least_growth(old, costs):
    """Both positive increments must attain their separate lower bounds."""
    floor = list(map(min, zip(*costs.values(), strict=True)))
    sectors, lines = map(max, old, floor)
    joint = [i for i, (s, z) in costs.items() if s <= sectors and z <= lines]
    return floor, joint


def write_proofs(obj):
    """Proof by exact attainable minima, without converting units into prices."""
    if any(op.kind != "st" for op in obj.warps):
        return dict(reason="not_pure_write"), {}
    if obj.launch.grid == (1, 1):
        return dict(reason="single_CTA"), {}
    support = writes(obj)
    if support is None:
        return dict(reason="same_word_different_CTAs"), {}
    points, shapes = support
    base, width, q = obj.base, obj.matrix.width, obj.q
    u = obj.matrix.words_per_unit(obj.units.sector_bytes)
    units = (u, q)

    def summary(p):
        return {
            name: ownership(points, base, width + p, unit)
            for name, unit in zip(("sectors", "lines"), units, strict=True)
        }

    initial = summary(0)
    result = dict(baseline=initial)
    if initial["lines"]["peak"] <= 1:
        return dict(result, reason="already_exclusive"), {}
    isolated, cuts = isolated_indices(points, base, width, q, range(1, len(obj.a)))
    result.update(boundary_types=cuts, isolated_indices=isolated)
    if not isolated:
        return dict(result, reason="no_isolation"), {}
    # Compute the obstruction BEFORE applying other guards. Do not increase
    # the permitted cost by discarding a cheaper but otherwise unsuitable pad.
    old = [obj.a[0][1], obj.a[0][5]]
    costs = {i: [obj.a[i][1], obj.a[i][5]] for i in isolated}
    floor, minimal = least_growth(old, costs)
    result.update(warp_baseline=old, warp_minimum=floor, joint_cost_indices=minimal)
    if not minimal:
        return dict(result, reason="incompatible_minima"), {}
    scores = obj.index_score(0)
    failed = Counter()
    found = {}
    for i in minimal:
        if obj.a[i][3] > obj.a[0][3]:
            failed["thread_sectors"] += 1
            continue
        row = row_safety(shapes, base, width, i, units)
        if row is None:
            failed["row_footprint"] += 1
            continue
        actual = None
        for p in obj.lifts(i):
            current = obj.index_score(p)
            if not no_worse(current, scores):
                failed["D"] += 1
                continue
            if actual is None:
                actual = summary(i)
                # Line isolation already implies sector isolation by nesting.
                if actual["lines"]["peak"] != 1:
                    raise ArithmeticError("isolation proof and ownership disagree")
            found[p] = dict(
                gain="exclusive_write",
                allowance_lines=0,
                ownership=actual,
                warp=costs[i],
                thread_sectors=[obj.a[0][3], obj.a[i][3]],
                original_V=obj.requests.better_or_equal(i, 0),
                growth=request_growth(obj, p),
                D=data(current),
                row_types=len(shapes),
                improved_row_types_by_unit=row,
            )
    result.update(rejected=dict(failed), eligible=sorted(found))
    return result, found
