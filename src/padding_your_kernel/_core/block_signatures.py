"""Exact translation classes for the validated integer access grammar.

One class retains every lane slot, operation and step. Only a *common* row
and column translation by multiples of q is removed. Each class tracks the
extreme translations as well as its multiplicity so that even skipped blocks
are checked against the logical bounds.
"""

from dataclasses import dataclass
from math import gcd, lcm
from operator import add, eq, floordiv, ge, gt, le, lt, mod, mul, ne, not_, sub


def _constant(node):
    return node[0] == "aff" and not any(node[1][:-1])


def _shift(node, axis):
    """Return h,d with f(b+h) = f(b)+d. None leaves the axis uncompressed."""
    op, *args = node
    if op == "aff":
        return 1, args[0][axis + 2]
    if op is not_:
        return _shift(args[0], axis)
    if op in (all, any):
        parts = [_shift(child, axis) for child in args[0]]
        if None in parts:
            return None
        return lcm(*(p for p, _ in parts)), 0
    a, b = args
    if op is mul:
        k, term = (a, b) if _constant(a) else (b, a)
        h, d = _shift(term, axis)
        return h, d * k[1][-1]
    h, d = _shift(a, axis)
    if op in (floordiv, mod):
        k = b[1][-1]
        n = k // gcd(k, d)
        return h * n, d * n // k if op is floordiv else 0
    j, e = _shift(b, axis)
    n = lcm(h, j)
    d, e = d * (n // h), e * (n // j)
    if op in (add, sub):
        return n, op(d, e)
    return (n, 0) if d == e else None


def _convex_period(node, axis):
    """On each residue, every comparison is affine in the block index.

    Conjunction and equality preserve convex true sets. Negation, != and
    disjunction in a moving predicate conservatively force enumeration.
    """
    op, *args = node
    if op is all:
        sizes = [_convex_period(x, axis) for x in args[0]]
        return None if None in sizes else lcm(*sizes)
    if op in (lt, le, gt, ge, eq):
        return lcm(*(_shift(x, axis)[0] for x in args))
    return None


def _period(launch, axis, q, *, open_only=False):
    changes = []
    h = 1
    for _, ops in launch.phases:
        for op in ops:
            if op.where is not None:
                pred = _shift(op.where.tree, axis)
                size = (
                    pred[0]
                    if pred is not None
                    else (_convex_period(op.where.tree, axis) if open_only else None)
                )
                if size is None:
                    return None
                h = lcm(h, size)
            row, col = _shift(op.row.tree, axis), _shift(op.col.tree, axis)
            if op.clip and (row[1] or col[1]):
                return None
            changes.append((row, col))
            h = lcm(h, row[0], col[0])
    slopes = {tuple(d * (h // p) for p, d in change) for change in changes}
    if len(slopes) != 1:
        return None
    dr, dc = slopes.pop()
    n = q // gcd(q, dr, dc)
    return h * n, dr * n, dc * n


def _segments(lo, hi, size, period):
    """Peel partial blocks. Represent the remaining arithmetic progressions."""
    start, stop = lo // size, (hi - 1) // size + 1
    if lo % size:
        yield start, 1, (0, 0)
        start += 1
    end = stop - int(bool(hi % size))
    h, dr, dc = period or (max(1, end - start), 0, 0)
    for b in range(start, min(end, start + h)):
        n = (end - 1 - b) // h
        yield b, n + 1, (n * dr, n * dc)
    if start <= end < stop:
        yield end, 1, (0, 0)


# Local normal form (expression key, additive constant, min bound, max bound).
# Bounds need only be conservative. Unresolved predicates retain their full key.
def _value(key, offset, lo, hi):
    return (None, lo, lo, hi) if lo == hi else (key, offset, lo, hi)


def _local(node, block, spans):
    op, *args = node
    if op == "aff":
        x, y, i, j, t, c = args[0]
        offset = c + i * block[0] + j * block[1]
        key = (x, y, t)
        ends = [a * b for a, b in zip(key, spans)]
        return _value(
            key,
            offset,
            offset + sum(min(0, v) for v in ends),
            offset + sum(max(0, v) for v in ends),
        )
    if op is not_:
        part = _local(args[0], block, spans)
        return not part if type(part) is bool else (op, part)
    if op in (all, any):
        return _combine(op, (_local(child, block, spans) for child in args[0]))
    a, b = args
    u, k, lo, hi = _local(a, block, spans)
    if op in (floordiv, mod):
        d = b[1][-1]
        low, high = lo // d, hi // d
        if low == high:
            if op is floordiv:
                return None, low, low, low
            return _value(u, k - low * d, lo - low * d, hi - low * d)
        key = (op, u, k % d, d)
        return (
            _value(key, k // d, low, high)
            if op is floordiv
            else _value(key, 0, 0, d - 1)
        )
    v, j, low, h = _local(b, block, spans)
    if op is mul:
        if u is None:
            u, k, lo, hi, j = v, j, low, h, k
        return _value((mul, u, j), k * j, min(lo * j, hi * j), max(lo * j, hi * j))
    if op in (add, sub):
        a, b = (low, h) if op is add else (h, low)
        return _value((op, u, v), op(k, j), op(lo, a), op(hi, b))
    return _compare(op, (u, k, lo, hi), (v, j, low, h))


def _compare(op, left, right):
    u, k, lo, hi = left
    v, j, low, high = right
    if u == v:
        return op(k, j)
    if hi < low or high < lo:
        return op(lo, low)
    if op in (lt, le, gt, ge) and op(hi, low) == op(lo, high):
        return op(hi, low)
    if op in (eq, ne) and lo == hi and low == high:
        return op(lo, low)
    return op, u, v, k - j


def _combine(op, items):
    remaining = []
    for item in items:
        if type(item) is bool:
            if item == (op is any):
                return item
        else:
            remaining.append(item)
    return (op, tuple(remaining)) if remaining else op is all


def _signature(launch, block, q):
    nx, ny = launch.block
    x, y = nx * block[0], ny * block[1]
    x0, x1, y0, y1 = launch.domain
    mask = max(0, x0 - x), min(nx, x1 - x), max(0, y0 - y), min(ny, y1 - y)
    key, origin = [], None
    for count, ops in launch.phases:
        spans = nx - 1, ny - 1, count - 1
        for op in ops:
            guard = True if op.where is None else _local(op.where.tree, block, spans)
            if guard is False:
                key.append(None)
                continue
            values = []
            for term, delta, size in (
                (op.row, op.dr, launch.matrix.rows),
                (op.col, op.dc, launch.matrix.width),
            ):
                u, c, lo, hi = _local(term.tree, block, spans)
                item = u, c + delta, lo + delta, hi + delta
                if op.clip:
                    guard = _combine(
                        all,
                        (
                            guard,
                            _compare(ge, item, (None, 0, 0, 0)),
                            _compare(lt, item, (None, size, size, size)),
                        ),
                    )
                values.append(item[:2])
            if guard is False:
                key.append(None)
                continue
            if origin is None:
                origin = tuple(c // q * q for _, c in values)
            key.append((guard, tuple((u, c - z) for (u, c), z in zip(values, origin))))
    if origin is not None:
        return (mask, tuple(key)), origin


@dataclass
class Family:
    block: tuple
    origin: tuple
    tiles: list | None = None
    copies: int = 0
    low: tuple = (0, 0)
    high: tuple = (0, 0)

    def add(self, nx, ny, origin, dx, dy):
        self.copies += nx * ny
        z = tuple(c - d for c, d in zip(origin, self.origin))
        if self.tiles is not None:
            sx = tuple(c // max(1, nx - 1) for c in dx)
            sy = tuple(c // max(1, ny - 1) for c in dy)
            self.tiles.append((z, nx, ny, sx, sy))
        self.low = tuple(
            min(w, c + min(0, a) + min(0, b)) for w, c, a, b in zip(self.low, z, dx, dy)
        )
        self.high = tuple(
            max(w, c + max(0, a) + max(0, b))
            for w, c, a, b in zip(self.high, z, dx, dy)
        )

    def translations(self):
        """Each tile enumerates distinct physical owners, even at identical addresses."""
        for (r, c), nx, ny, (a, b), (d, e) in self.tiles:
            for j in range(ny):
                for i in range(nx):
                    yield r + i * a + j * d, c + i * b + j * e

    def check(self, matrix, low, high):
        matrix.check_positions(
            (tuple(map(add, low, self.low)), tuple(map(add, high, self.high)))
        )


def _axis(launch, axis, q):
    period = _period(launch, axis, q)
    alternative = _period(launch, axis, q, open_only=True) if period is None else None
    lo, hi = launch.domain[2 * axis : 2 * axis + 2]
    segments = _segments(lo, hi, launch.block[axis], period or alternative)
    return segments, alternative[0] if alternative else 0


def _open(launch, block):
    for count, ops in launch.phases:
        spans = launch.block[0] - 1, launch.block[1] - 1, count - 1
        for op in ops:
            if op.where is not None and _local(op.where.tree, block, spans) is not True:
                return False
    return True


def _tiles(launch, q):
    """Collapse a moving convex mask only on a proven all-active rectangle."""
    ix, hx = _axis(launch, 0, q)
    iy, hy = _axis(launch, 1, q)
    xs = tuple(ix)
    for j, ny, dy in iy:
        for i, nx, dx in xs:
            k = (nx - 1) * hx
            height = (ny - 1) * hy
            if (k or height) and not all(
                _open(launch, (x, y)) for x in {i, i + k} for y in {j, j + height}
            ):
                # Only the moving axes need expansion. A regular period
                # preserves the predicate even when it is partly active.
                for b in range(ny if height else 1):
                    for a in range(nx if k else 1):
                        yield (
                            (i + a * hx, j + b * hy),
                            1 if k else nx,
                            1 if height else ny,
                            (0, 0) if k else dx,
                            (0, 0) if height else dy,
                        )
            else:
                yield (i, j), nx, ny, dx, dy


def families(launch, q, *, keep_members=False):
    items = {}
    for block, nx, ny, dx, dy in _tiles(launch, q):
        pair = _signature(launch, block, q)
        if pair is None:
            continue
        key, origin = pair
        if key not in items:
            items[key] = Family(block, origin, [] if keep_members else None)
        items[key].add(nx, ny, origin, dx, dy)
    return items.values()


def representatives(launch, q, allow_empty):
    """Exact second deduplication also merges syntactically distinct masks."""
    groups = {}
    for family in families(launch, q):
        steps = tuple(launch.steps(*family.block))
        first = next(
            (pt for s in steps for _, op in s for pt in op.coords if pt is not None),
            None,
        )
        if first is None:
            continue
        r, c = (v // q * q for v in first)
        low_r = high_r = first[0]
        low_c = high_c = first[1]

        def relative(pt):
            nonlocal low_r, high_r, low_c, high_c
            if pt is None:
                return None
            y, x = pt
            low_r, high_r = min(y, low_r), max(y, high_r)
            low_c, high_c = min(x, low_c), max(x, high_c)
            return y - r, x - c

        key = tuple(
            tuple((w, op.kind, tuple(map(relative, op.coords))) for w, op in step)
            for step in steps
        )
        family.check(launch.matrix, (low_r, low_c), (high_r, high_c))
        item = groups.setdefault(key, [family.block, steps, 0])
        item[2] += family.copies
    if not groups and not allow_empty:
        raise ValueError("no active target accesses")
    yield from map(tuple, groups.values())
