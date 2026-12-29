"""Exact group reductions for the rectangular index projections in model.py.

A range may be shortened only when translating its index translates EVERY
member of a group equally. The translation must preserve the required phase.
"""

from itertools import product
from math import gcd

from .parametric import DEFAULT_UNITS, RequestProfile, WarpOp


def _period(ops, axis, words, step=1):
    shifts = {op.shift(axis) for op in ops}
    if len(shifts) != 1:
        return None  # relative positions can change, including sector sharing
    return words // gcd(words, step) if any(shifts.pop()) else 1


def _runs(lo, hi, period):
    """One representative and its multiplicity per phase in [lo,hi)."""
    n = period or (hi - lo)
    for i in range(lo, min(hi, lo + n)):
        yield i, 1 + (hi - i - 1) // n


def _blocks(lo, hi, size, period):
    # Keep both boundaries even when one happens to be an unmasked CTA.
    left, right = lo // size, (hi - 1) // size
    yield left, 1
    if left < right:
        yield from _runs(left + 1, right, period)
        yield right, 1


def _ctas(launch, ops, words):
    x0, x1, y0, y1 = launch.domain
    bx, by = launch.block
    xs = _blocks(x0, x1, bx, _period(ops, "x", words, bx))
    ys = _blocks(y0, y1, by, _period(ops, "y", words, by))
    for (x, n), (y, m) in product(xs, ys):
        yield (x, y), n * m


def translated_blocks(launch, ops, words):
    """Representatives for *maxima* over blocks, including placement.

    Require the same active mask and a single common translation for ALL
    projections, by whole multiples of words in both axes. All line labels
    then move by one common integer, rotating sets and slices. The family
    with arbitrary band phase is closed under that translation as well.
    """
    if len(ops) == 1 or all(
        _period(ops, axis, words) is not None for axis in ("x", "y")
    ):
        for cta, _ in _ctas(launch, ops, words):
            yield cta
        return
    seen = set()
    bx, by = launch.block
    x0, x1, y0, y1 = launch.domain
    for cta, _ in _ctas(launch, ops, words):
        x, y = cta[0] * bx, cta[1] * by
        clip = (max(0, x0 - x), min(bx, x1 - x), max(0, y0 - y), min(by, y1 - y))
        corners = [op.point(x, y, 0) for op in ops]
        r0, c0 = (v // words * words for v in corners[0])
        key = clip, tuple((r - r0, c - c0) for r, c in corners)
        if key not in seen:
            seen.add(key)
            yield cta


def _interval_key(ranges, period, separation):
    """Keep the exact relative geometry until two intervals are disjoint enough."""
    key = []
    end = None
    for lo, role, hi in sorted(ranges):
        key.append(
            (role, lo % period, min(separation, lo - end) if end is not None else 0)
        )
        end = hi if end is None else max(hi, end)
    return tuple(key)


def _local_key(launch, cta, ops, counts, width, q, period, gap):
    """Two interval axes preserve equality, order and position within each line.

    Row clusters cannot share labels across a gap d if (d-1)*width+1 >= q.
    On one row, points q words apart cannot share a label. A line spanning
    distinct rows must stay within q words of the intervening row ends.
    Include both column ends as immutable anchors to preserve these cases.
    """
    x, y = (i * n for i, n in zip(cta, launch.block, strict=True))
    a, b, c, d = launch.domain
    left, right = max(a, x), min(b, x + launch.block[0])
    top, bottom = max(c, y), min(d, y + launch.block[1])
    bounds = (left - x, right - x, top - y, bottom - y)
    rows = []
    columns = [(0, -2, 0), (width - 1, -1, width - 1)]
    lengths = {"x": right - left, "y": bottom - top}
    for j, (op, n) in enumerate(zip(ops, counts, strict=True)):
        r, col = op.point(left, top, 0)
        lengths["t"] = n
        rows.append((r, j, r + lengths.get(op.row, 1) - 1))
        columns.append((col, j, col + lengths.get(op.col, 1) - 1))
    return bounds, _interval_key(rows, period, gap), _interval_key(columns, q, q)


def read_classes(launch, matrix, ops, line_bytes, pad=None):
    """Local equivalence only. Physical placement and ownership use other proofs."""
    q = matrix.words_per_unit(line_bytes)
    ops = tuple(ops)
    blocks = _ctas(launch, ops, q)
    if all(_period(ops, axis, q) is not None for axis in ("x", "y")):
        yield from blocks
        return
    extents = {}
    for phase in launch.phases:
        for op in phase.ops:
            extents[op] = max(phase.count, extents.get(op, 0))
    counts = tuple(extents[op] for op in ops)
    gap = 1 + (q - 1 + matrix.width - 1) // matrix.width
    period = q
    if pad is not None:
        period = q // gcd(q, matrix.width, pad)
        if (
            not matrix.base % line_bytes
            and not matrix.width % q
            and (pad >= q - 1 or not pad % q)
        ):
            gap = 1
    classes = {}
    for cta, n in blocks:
        key = _local_key(launch, cta, ops, counts, matrix.width, q, period, gap)
        classes.setdefault(key, [cta, 0])[1] += n
        # Flushing only bounds temporary storage. A later repeat may be
        # evaluated twice; neither occurrences nor their weights are lost.
        if len(classes) == 256:
            yield from classes.values()
            classes.clear()
    yield from classes.values()


def _normalized(op, points, words):
    # Relative coordinates are used only for translation-invariant counts.
    r0, c0 = (
        min(p[i] for p in points if p is not None) // words * words for i in (0, 1)
    )
    return WarpOp(
        op.matrix,
        op.kind,
        tuple((p[0] - r0, p[1] - c0) if p is not None else None for p in points),
    )


def _thread_profile(launch, matrix, sector_bytes):
    """A union per (thread, direction), including all phases of that thread."""
    profile = RequestProfile(matrix, sector_bytes)
    x0, x1, y0, y1 = launch.domain
    q = matrix.words_per_unit(sector_bytes)
    for kind in ("ld", "st"):
        ops = {}
        for phase in launch.phases:
            for op in phase.ops:
                if op.matrix == matrix and op.kind == kind:
                    # Same projections restart at t=0 in every phase.
                    ops[op] = max(
                        ops.get(op, 0), phase.count if any(op.shift("t")) else 1
                    )
        if not ops:
            continue
        xs = _runs(x0, x1, _period(ops, "x", q))
        ys = _runs(y0, y1, _period(ops, "y", q))
        for (x, n), (y, m) in product(xs, ys):
            points = (op.point(x, y, t) for op, end in ops.items() for t in range(end))
            profile.add_group(kind, points, n * m)
    return profile


def footprint(launch, matrix, pad, kind=None, *, units=DEFAULT_UNITS):
    """Count physical-pitch address intervals touched, never synthetic warp IDs.

    The image of each projection is a rectangle, or a diagonal when both
    indices use the same variable. Merge sorted intervals across row edges.
    """
    x0, x1, y0, y1 = launch.domain
    intervals = set()
    for phase in launch.phases:
        for op in phase.ops:
            if op.matrix != matrix or (kind is not None and op.kind != kind):
                continue
            r, c = op.point(x0, y0, 0)
            R, C = op.point(x1 - 1, y1 - 1, phase.count - 1)
            for i in range(r, R + 1):
                lo, hi = (c + i - r,) * 2 if op.row == op.col else (c, C)
                intervals.add((i, lo, hi))
    width = matrix.width + pad
    base = matrix.base // matrix.element_bytes
    result = {}
    rows = sorted(intervals)
    for unit in dict.fromkeys((units.sector_bytes, units.line_bytes, 4096)):
        q = matrix.words_per_unit(unit)
        last, total = -1, 0
        for row, left, right in rows:
            origin = base + row * width
            first, end = (origin + left) // q, (origin + right) // q
            total += max(0, end - max(first, last + 1) + 1)
            last = max(last, end)
        result[unit] = total
    return result
