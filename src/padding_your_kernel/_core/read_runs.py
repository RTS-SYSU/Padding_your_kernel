"""Compact masked read loops with a fixed predicate and a common step per role."""

from collections import Counter, defaultdict
from dataclasses import replace
from math import gcd

from .block_signatures import _shift, families
from .grouping import _runs
from .parametric import WarpOp
from .read_positions import _group


def _progressions(launch):
    result = []
    for length, ops in launch.phases:
        for op in ops:
            if op.kind != "ld":
                return None
            if length == 1:
                result.append((1, 0, 0))
                continue
            if op.clip or op.where is not None and _shift(op.where.tree, 2) != (1, 0):
                return None
            (h, dr), (j, dc) = _shift(op.row.tree, 2), _shift(op.col.tree, 2)
            if h != 1 or j != 1:
                return None
            result.append((length, dr, dc))
    return result if any(n > 1 for n, _, _ in result) else None


def _move(coords, r, c):
    return tuple(None if pt is None else (pt[0] + r, pt[1] + c) for pt in coords)


def _points(series):
    for r, c, n, dr, dc in series:
        for t in range(n if dr or dc else 1):
            yield (r + t * dr, c + t * dc)


class ReadRuns:
    """Expand only if a witness needs the individual request boundaries."""

    def __init__(self, phases):
        self.phases = phases
        self.runs = [item for phase in phases for item in phase]

    def items(self):
        for w, op, (n, dr, dc) in self.runs:
            if not (dr or dc):
                yield (w, op), n
                continue
            for t in range(n):
                yield (w, WarpOp(op.matrix, "ld", _move(op.coords, dr * t, dc * t))), 1

    def __iter__(self):
        # Window witnesses index the first occurrence of each distinct
        # load in the original phase, t, warp and operation order.
        seen = set()
        for phase in self.phases:
            if not phase:
                continue
            length = (
                phase[0][2][0] if any(dr or dc for _, _, (_, dr, dc) in phase) else 1
            )
            for t in range(length):
                for _, op, (_, dr, dc) in phase:
                    coords = _move(op.coords, dr * t, dc * t) if t else op.coords
                    if coords not in seen:
                        seen.add(coords)
                        yield WarpOp(op.matrix, "ld", coords)

    def segments(self):
        """Coalesce horizontally before applying the strided translation."""
        rows = defaultdict(set)
        for _, op, step in self.runs:
            for pt in op.coords:
                if pt is not None:
                    rows[step, pt[0]].add(pt[1])
        for ((n, dr, dc), r), cols in rows.items():
            if not dr and abs(dc) == 1:
                k = (n - 1) * dc
                for c in cols:
                    yield r, c + min(0, k), c + max(0, k)
                continue
            seq = sorted(cols)
            left = right = seq[0]
            for c in [*seq[1:], None]:
                if c == right + 1:
                    right = c
                    continue
                for t in range(n if dr or dc else 1):
                    yield r + dr * t, left + dc * t, right + dc * t
                left = right = c


def _bounds(series):
    """Coordinates on each axis are affine even for a negative step."""
    ends = [(r + dr * (n - 1), c + dc * (n - 1)) for r, c, n, dr, dc in series]
    ends.extend((r, c) for r, c, *_ in series)
    return tuple(map(min, zip(*ends))), tuple(map(max, zip(*ends)))


def compressed(obj, counter):
    """Fill the usual request, per-thread, replicated-read and support views."""
    launch, q, m = obj.launch, obj.q, obj.matrix
    shifts = _progressions(launch)
    if shifts is None:
        return False
    start = replace(launch, phases=tuple((1, ops) for _, ops in launch.phases))
    thread_classes = Counter()
    for family in families(launch, q):
        copies = family.copies
        phases = []
        lanes = defaultdict(list)
        for step in start.steps(*family.block, with_roles=True):
            trace = []
            phases.append(trace)
            groups = defaultdict(list)
            for w, op, role in step:
                trace.append((w, op, shifts[role]))
                groups[role].append(op)
                for j, pt in enumerate(op.coords):
                    if pt is not None:
                        lanes[w, j].append((*pt, *shifts[role]))
            for role, warps in groups.items():
                n, dr, dc = shifts[role]
                period = q // gcd(q, dr, dc)
                for t, k in _runs(0, n, period):
                    rows = []
                    for op in warps:
                        pts = _move(op.coords, t * dr, t * dc)
                        rows.append(frozenset(pts) - {None})
                        r0, c0 = (min(p[i] for p in rows[-1]) // q * q for i in (0, 1))
                        rep = WarpOp(m, "ld", _move(pts, -r0, -c0))
                        obj.masked_roles[role][rep] += copies * k
                    _group(rows, q, copies * k, obj.read_copies)
        if not any(phases):
            continue
        for series in lanes.values():
            low, high = _bounds(series)
            family.check(m, low, high)
            a, b = (x // q * q for x in low)
            key = tuple((r - a, c - b, n, dr, dc) for r, c, n, dr, dc in series)
            thread_classes[key] += copies
        requests = ReadRuns(phases)
        obj.masked_reads.append(requests)
        obj.masked_incidence.append((family.block, copies, requests))
        obj.masked_ctas.append(family.block)
        obj.masked_families.append(family)
    for seq, copies in thread_classes.items():
        counter.threads.add_group("ld", _points(seq), copies)
    return True
