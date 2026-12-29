"""Six additive quantities and an unordered CTA union bound.

Factored from the frozen geometry identities. The alignment reduction here
uses the requested line size. No routing parameter or window is fixed.
"""

from collections import Counter, defaultdict
from functools import lru_cache
from math import gcd

from .grouping import _ctas, _normalized, _period, _runs, _thread_profile
from .parametric import RequestProfile, _integer


def _warp_coefficients(launch, matrix, line):
    """Translation by a whole line preserves both cardinalities and D for B=L."""
    words = matrix.words_per_unit(line)
    groups = Counter()
    for phase in launch.phases:
        for op in phase.ops:
            if op.matrix != matrix:
                continue
            origins = Counter()
            for cta, n in _ctas(launch, [op], words):
                for w in range(launch.warps):
                    lanes = launch.lanes(cta, w)
                    if any(point is not None for point in lanes):
                        coords = tuple(
                            op.point(*lane, 0) if lane is not None else None for lane in lanes
                        )
                        origins[_normalized(op, coords, words)] += n
            rt, ct = op.shift("t")
            for t, m in _runs(0, phase.count, _period([op], "t", words)):
                for first, n in origins.items():
                    coords = tuple(
                        (p[0] + rt * t, p[1] + ct * t) if p is not None else None
                        for p in first.coords
                    )
                    groups[_normalized(op, coords, words)] += n * m
    return groups


def _joint_rows(launch, matrix):
    """Can we separate the per-thread union into x and y row intervals?"""
    roles = defaultdict(dict)
    for phase in launch.phases:
        for op in phase.ops:
            if op.matrix != matrix:
                continue
            if op.row not in ("x", "y") or op.col != "t":
                return None
            group = roles[op.kind, op.row]
            group[op] = max(group.get(op, 0), phase.count)
    if not any((k, "x") in roles and (k, "y") in roles for k in ("ld", "st")):
        return None
    return roles


def _union_count(roles, domain, matrix, kind, q, p):
    """Sum of per-thread union cardinalities. Count each sector by pairs
    (x,y) using it on at least one stream, merging overlaps on each axis.
    """
    pitch, base = matrix.width + p, matrix.base // matrix.element_bytes
    x0, x1, y0, y1 = domain
    events = defaultdict(lambda: [0, 0])
    for k, (axis, lo, hi) in enumerate((("x", x0, x1), ("y", y0, y1))):
        ops = roles.get((kind, axis))
        if not ops:
            continue
        for i in range(lo, hi):
            spans = []
            for op, n in ops.items():
                a = base + (i + op.dr) * pitch + op.dc
                spans.append((a // q, (a + n - 1) // q + 1))
            last = -1
            for a, b in sorted(spans):
                if b > last:
                    events[max(last, a)][k] += 1
                    events[b][k] -= 1
                    last = b
    x = y = prev = total = 0
    for s, (dx, dy) in sorted(events.items()):
        total += (s - prev) * (x * (y1 - y0) + y * (x1 - x0) - x * y)
        prev, x, y = s, x + dx, y + dy
    return total


def broadcast_columns(launch, m, unit):
    """One common column and one thread-dependent column in successive rows."""
    if len(launch.phases) != 1 or launch.domain != (0, m.width, 0, 1):
        return False
    (phase,) = launch.phases
    keys = {(o.kind, o.row, o.col, o.dr, o.dc) for o in phase.ops if o.matrix == m}
    return (
        phase.count == m.rows
        and m.width >= m.words_per_unit(unit)
        and keys == {("ld", "t", 0, 0, 0), ("ld", "t", "x", 0, 0)}
    )


def _broadcast_union(m, q, p):
    # A thread can share the row's first interval or the first of the
    # following row. The rows are at least a full sector apart.
    a, stride = m.base // m.element_bytes, m.width + p
    count = 2 * m.width * m.rows
    for r in range(m.rows):
        count -= q - (a + r * stride) % q
        if r + 1 < m.rows:
            count -= max(0, (a + (r + 1) * stride) % q - p)
    return count


class Coefficients:
    """Warp coefficients and per-thread unions, including explicit masks."""

    def __init__(self, matrix, units):
        units.validate(matrix.element_bytes, units.line_bytes)
        self.matrix, self.units = matrix, units
        self.sectors = RequestProfile(matrix, units.sector_bytes)
        self.lines = RequestProfile(matrix, units.line_bytes)
        self.threads = RequestProfile(matrix, units.sector_bytes)
        self.joint = None
        self.broadcast = False
        self.warps = Counter()

    def add(self, op, copies):
        self.warps[op] += copies
        self.sectors.add(op, copies)
        self.lines.add(op, copies)

    def add_block(self, stream, copies=1):
        if self.joint is not None:
            raise ValueError("cannot extend an existing rectangular launch")
        threads = defaultdict(set)
        for warp, op in stream:
            if not _integer(warp) or warp >= 32:
                raise ValueError("invalid warp")
            if op.matrix != self.matrix:
                continue
            self.add(op, copies)
            for lane, pos in enumerate(op.coords):
                if pos is not None:
                    threads[warp, lane, op.kind].add(pos)
        for (_, _, kind), positions in threads.items():
            self.threads.add_group(kind, positions, copies)

    @classmethod
    def rectangular(cls, launch, matrix, units):
        if launch.matrices.get(matrix.name) != matrix:
            raise ValueError("unknown target")
        obj = cls(matrix, units)
        for op, n in _warp_coefficients(launch, matrix, units.line_bytes).items():
            obj.add(op, n)
        roles = _joint_rows(launch, matrix)
        if roles is not None:
            obj.joint = roles, launch.domain
        elif broadcast_columns(launch, matrix, units.sector_bytes):
            obj.broadcast = True
        else:
            obj.threads = _thread_profile(launch, matrix, units.sector_bytes)
        return obj

    def table(self, max_pad):
        """Return six unit-weight counts. Per-request signs are checked separately."""
        if not _integer(max_pad):
            raise ValueError("nonnegative padding limit required")
        m = self.matrix
        u = m.words_per_unit(self.units.sector_bytes)
        a = []

        @lru_cache(maxsize=None)
        def thread(p):
            if self.broadcast:
                return _broadcast_union(m, u, p), 0
            if self.joint is None:
                return self.threads.requests(p)
            roles, domain = self.joint
            return tuple(_union_count(roles, domain, m, k, u, p) for k in ("ld", "st"))

        for p in range(max_pad + 1):
            index = p if p < u else u + p % u
            a.append((*self.sectors.requests(p), *thread(index), *self.lines.requests(p)))
        return a


def cta_upper(launch, m, line, n):
    """Enclose each distinct target LD over an entire active CTA.

    The start of a clipped block and the start of each full block residue
    are both possible. Overlap between reads/rows is charged only upwards.
    The box also covers diagonal projections.
    """
    q = m.words_per_unit(line)
    x0, x1, y0, y1 = launch.domain
    bx, by = launch.block

    def starts(lo, hi, size):
        left = (lo + size - 1) // size * size
        return {lo % q} | {v % q for v in range(left, min(hi, left + q * size), size)}

    xs, ys = starts(x0, x1, bx), starts(y0, y1, by)
    reads = {}
    for phase in launch.phases:
        for op in phase.ops:
            if op.kind == "ld" and op.matrix == m:
                reads[op] = max(reads.get(op, 0), phase.count)
    boxes = []
    for op, count in reads.items():
        sizes = {"x": min(x1 - x0, bx), "y": min(y1 - y0, by), "t": count}
        anchors = {op.point(x, y, 0) for x in xs for y in ys}
        boxes.append((sizes.get(op.row, 1), sizes.get(op.col, 1), anchors))
    out = []
    for p in range(min(2 * q, n)):
        step, b = m.width + p, m.base // m.element_bytes
        period = q // gcd(q, step)
        total = 0
        for nr, nc, anchors in boxes:
            copies, tail = divmod(nr, period)
            zs = {(b + r * step + c) % q for r, c in anchors}
            total += max(
                sum(
                    (copies + (r < tail)) * (1 + ((z + r * step) % q + nc - 1) // q)
                    for r in range(period)
                )
                for z in zs
            )
        extent = 1 + (b % q + (m.rows - 1) * step + m.width - 1) // q
        out.append(min(total, extent) * line)
    return [out[p if p < q else q + p % q] for p in range(n)]
