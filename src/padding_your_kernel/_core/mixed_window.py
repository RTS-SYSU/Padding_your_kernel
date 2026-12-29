"""Short certificate when the full read envelope excludes every positive pitch.

Only a genuinely mixed target can use this certificate. It has no read-only
allowance, no H and no exclusive-write proof. If even one positive residue
survives the necessary Q test, the caller must run the ordinary solver.
"""

from collections import defaultdict
from dataclasses import dataclass, field, replace
from operator import add, floordiv, mod, mul, not_, sub
from types import SimpleNamespace

from .block_signatures import _shift, families
from .index_demand import DEFAULT_CACHE, data, physical
from .low_bits import discrepancy, modulus_bound
from .window_demand import _compact, _count, _spans


@dataclass
class _Counts:
    width: int
    base: int
    sector: int
    q: int
    totals: list = field(default_factory=lambda: [0] * 6)
    active: list = field(default_factory=lambda: [0, 0])
    shapes: dict = field(default_factory=dict)
    max_points: int = 0
    max_read: int = 0

    def requests(self, multiplicity, copies, active, sectors, lines):
        for d, reps in enumerate(multiplicity):
            weight = copies * reps
            self.active[d] += active * weight
            self.totals[d] += sectors * weight
            self.totals[4 + d] += lines * weight


def _geometry(launch):
    """Factor coincident projections only for the mixed full-window test.

    Request sums use directional multiplicities. The footprint and every
    lane's set use a single image for each direction present. A column,
    row and guard invariant under t -> t+1 permit one step with weight n.
    Use the original launch to choose CTA families and to check all bounds.
    """
    phases, weights = [], []
    for extent, ops in launch.phases:
        keys = {}
        for op in ops:
            trees = op.row.tree, op.col.tree, op.where.tree if op.where else None
            key = trees, op.dr, op.dc, op.clip
            if key not in keys:
                fixed = extent > 1 and all(
                    t is None or _shift(t, 2) == (1, 0) for t in trees
                )
                keys[key] = len(weights), extent if fixed else 1
                phases.append((1 if fixed else extent, (op,)))
                weights.append([0, 0])
            i, copies = keys[key]
            weights[i][op.kind == "st"] += copies
    return replace(launch, phases=tuple(phases)), weights


def _scalar(launch, family, counts, weights):
    """Streaming exact-integer fallback. No allocation for the entire grid."""
    lanes, rows = defaultdict(set), defaultdict(set)
    n, base = family.copies, counts.base
    for step in launch.steps(*family.block, with_roles=True):
        for w, op, role in step:
            mult = weights[role]
            pts = [p for p in op.coords if p is not None]
            if not pts:
                continue
            family.check(
                launch.matrix, tuple(map(min, zip(*pts))), tuple(map(max, zip(*pts)))
            )
            counts.max_points = max(counts.max_points, len(set(pts)))
            words = [base + r * counts.width + c for r, c in pts]
            tags = sorted(x // counts.q for x in words)
            key = (-1,) * (32 - len(tags)) + tuple(x - tags[0] for x in tags)
            counts.shapes.setdefault(key, tuple(sorted(set(pts))))
            lines = len(set(tags))
            counts.requests(
                mult, n, len(pts), len({z // counts.sector for z in words}), lines
            )
            if mult[0]:
                counts.max_read = max(counts.max_read, lines)
                for r, c in pts:
                    rows[r].add(c)
            for lane, pt in enumerate(op.coords):
                if pt is not None:
                    r, c = pt
                    tag = (base + r * counts.width + c) // counts.sector
                    for d, ratio in enumerate(mult):
                        if ratio:
                            lanes[d, w, lane].add(tag)
    for (d, _, _), tags in lanes.items():
        counts.totals[2 + d] += n * len(tags)

    def segments():
        for r, cols in rows.items():
            seq = sorted(cols)
            lo = hi = seq[0]
            for x in seq[1:]:
                if x != hi + 1:
                    yield r, lo, hi
                    lo = x
                hi = x
            yield r, lo, hi

    return _compact(segments(), counts.q)


class _Wide(Exception):
    pass


def _check(n):
    if abs(n) >= 2**63:
        raise _Wide
    return n


def _bound(tree, spans):
    """Prove all intermediate signed integer operations safe *before* vectorizing."""
    op, *args = tree
    if op == "aff":
        return _check(
            sum(_check(abs(c)) * n for c, n in zip(args[0], spans, strict=True))
        )
    if op in (all, any):
        for child in args[0]:
            _bound(child, spans)
        return 1
    if op is not_:
        return _bound(args[0], spans)
    a, b = (_bound(arg, spans) for arg in args)
    if op in (add, sub):
        return _check(a + b)
    if op is mul:
        return _check(a * b)
    if op is floordiv:
        return a
    if op is mod:
        return b - 1
    return 1


def _fits(launch, counts):
    nx, ny = launch.block
    gx, gy = launch.grid
    try:
        for v in (
            nx * gx,
            ny * gy,
            launch.matrix.width,
            launch.matrix.rows,
            counts.base + counts.width * launch.matrix.rows,
            counts.q,
            counts.sector,
        ):
            _check(v)
        for n, ops in launch.phases:
            spans = nx - 1, ny - 1, gx - 1, gy - 1, _check(n) - 1, 1
            for op in ops:
                _check(_bound(op.row.tree, spans) + abs(op.dr))
                _check(_bound(op.col.tree, spans) + abs(op.dc))
                if op.where is not None:
                    _bound(op.where.tree, spans)
    except _Wide:
        return False
    return True


def _array(np, node, axes):
    # Interpret the checked, normalized expression tree. Do not execute the
    # original spelling, which can have much larger cancelling intermediates.
    op, *args = node
    if op == "aff":
        return sum((c * x for c, x in zip(args[0], axes, strict=True) if c), 0)
    if op is not_:
        return np.logical_not(_array(np, args[0], axes))
    if op in (all, any):
        out = op is all
        f = np.logical_and if out else np.logical_or
        for term in args[0]:
            out = f(out, _array(np, term, axes))
        return out
    return op(*(_array(np, term, axes) for term in args))


def _cardinality(np, sorted_rows):
    """-1 marks an inactive lane. Count distinct nonnegative labels by row."""
    return (sorted_rows[:, 0] >= 0).astype(np.int64) + np.count_nonzero(
        (sorted_rows[:, 1:] >= 0) & (sorted_rows[:, 1:] != sorted_rows[:, :-1]), axis=1
    )


def _warp_projection(np, words, mult, n, counts):
    if words.shape[1] % 32:
        words = np.pad(words, ((0, 0), (0, -words.shape[1] % 32)), constant_values=-1)
    requests = words.reshape(-1, 32)
    tags = np.sort(requests, axis=1)
    counts.max_points = max(counts.max_points, int(_cardinality(np, tags).max()))
    live = tags >= 0
    np.add(tags, counts.base, out=tags, where=live)
    sectors = int(_cardinality(np, tags // counts.sector).sum())
    tags //= counts.q
    lengths = _cardinality(np, tags)
    counts.requests(mult, n, int(np.count_nonzero(live)), sectors, int(lengths.sum()))
    if mult[0]:
        counts.max_read = max(counts.max_read, int(lengths.max()))
    first = np.min(tags, axis=1, where=live, initial=np.iinfo(np.int64).max)
    np.subtract(tags, first[:, None], out=tags, where=live)
    # Compare the complete relative sequences, never just a hash.
    key = (
        np.ascontiguousarray(tags).view(np.dtype((np.void, 32 * tags.itemsize))).ravel()
    )
    for j in np.unique(key, return_index=True)[1]:
        if live[j, -1]:
            signature = tuple(map(int, tags[j]))
            if signature not in counts.shapes:
                counts.shapes[signature] = tuple(
                    sorted(
                        {divmod(int(x), counts.width) for x in requests[j] if x >= 0}
                    )
                )


def _vector(np, launch, family, counts, weights):
    """Evaluate one translated block at a time, taking thread unions over all maps."""
    bx, by = family.block
    nx, ny = launch.block
    x0, x1, y0, y1 = launch.domain
    m, n = launch.matrix, family.copies
    lane = np.arange(nx * ny, dtype=np.int64)[None, :]
    tx, ty = lane % nx, lane // nx
    x, y = nx * bx + tx, ny * by + ty
    domain = (x0 <= x) & (x < x1) & (y0 <= y) & (y < y1)
    streams = ([], [])
    for (extent, (op,)), mult in zip(launch.phases, weights, strict=True):
        axes = tx, ty, bx, by, np.arange(extent, dtype=np.int64)[:, None], 1
        live = domain if op.where is None else domain & _array(np, op.where.tree, axes)
        r, c = (
            _array(np, op.row.tree, axes) + op.dr,
            _array(np, op.col.tree, axes) + op.dc,
        )
        ok = (0 <= r) & (r < m.rows) & (0 <= c) & (c < m.width)
        if op.clip:
            live = live & ok
        elif np.any(live & np.logical_not(ok)):
            raise ValueError("active lane outside logical matrix")
        if not np.any(live):
            continue
        # Check the actual active extrema across *all* translated members.
        rr, cc, mask = np.broadcast_arrays(r, c, live)
        lows = tuple(
            int(np.min(v, where=mask, initial=np.iinfo(np.int64).max)) for v in (rr, cc)
        )
        highs = tuple(int(np.max(v, where=mask, initial=0)) for v in (rr, cc))
        family.check(m, lows, highs)
        data = np.where(live, r, 0) * m.width + np.where(live, c, -1)
        words = np.broadcast_to(data, (extent, nx * ny))
        _warp_projection(np, words, mult, n, counts)
        for d, ratio in enumerate(mult):
            if ratio:
                streams[d].append(words)
    spans = ()
    lane_count = 0
    for d, items in enumerate(streams):
        if not items:
            continue
        if (
            d
            and len(items) == len(streams[0])
            and all(a is b for a, b in zip(items, streams[0]))
        ):
            counts.totals[3] += lane_count
            continue
        cells = np.concatenate(items, axis=0)
        if d == 0:
            words = np.unique(cells)
            words = words[words >= 0]
            gaps = (
                np.flatnonzero(
                    (words[1:] != words[:-1] + 1) | (words[1:] % m.width == 0)
                )
                + 1
            )
            left, right = words[np.r_[0, gaps]], words[np.r_[gaps - 1, len(words) - 1]]
            spans = _compact(
                (
                    (a // m.width, a % m.width, b % m.width)
                    for a, b in zip(left.tolist(), right.tolist(), strict=True)
                ),
                counts.q,
            )
        lanes = np.ascontiguousarray(cells.T)
        np.add(lanes, counts.base, out=lanes, where=lanes >= 0)
        lanes //= counts.sector
        lanes.sort(axis=1)
        lane_count = n * int(_cardinality(np, lanes).sum())
        counts.totals[2 + d] += lane_count
    return spans


def obstruction(launch, units, max_pad, *, vectorize=True, geometries=(DEFAULT_CACHE,)):
    if not max_pad or {op.kind for _, ops in launch.phases for op in ops} != {
        "ld",
        "st",
    }:
        return None
    m = launch.matrix
    base = m.base // m.element_bytes
    q = m.words_per_unit(units.line_bytes)
    counts = _Counts(m.width, base, m.words_per_unit(units.sector_bytes), q)
    reduced, multiplicity = _geometry(launch)
    np = None
    if vectorize and _fits(reduced, counts):
        try:
            import numpy as np
        except ImportError:
            pass
    footprints, weights = [], []
    for family in families(launch, q):
        spans = (
            _scalar(reduced, family, counts, multiplicity)
            if np is None
            else _vector(np, reduced, family, counts, multiplicity)
        )
        if spans:
            footprints.append((family.block, spans))
            weights.append(family.copies)
    if not all(counts.active):
        return None
    maxima, witnesses, sums = [], [], []
    # p>=q separates rows. Larger lifts repeat the full-window count modulo q.
    for p in range(min(max_pad, 2 * q - 1) + 1):
        sizes = [_count(_spans(s, base, m.width + p, q)) for _, s in footprints]
        value = max(sizes)
        if p and value <= maxima[0]:
            return None
        maxima.append(value)
        sums.append(sum(a * n for a, n in zip(sizes, weights, strict=True)))
        witnesses.append(sizes.index(value))
    obj = SimpleNamespace(
        matrix=m,
        q=q,
        base=base,
        hardware=DEFAULT_CACHE, geometries=geometries,
        shapes=tuple(counts.shapes.values()),
    )
    score = discrepancy(obj.shapes, base, m.width, q)
    obj.score = lambda p: score
    geometry = data(physical(obj, 0))
    full = dict(
        blocks=[list(b) for b, _ in footprints],
        baseline_by_block=[_count(_spans(s, base, m.width, q)) for _, s in footprints],
        max_lines_by_pad=maxima,
        witness_index_by_pad=witnesses,
        minimum_positive_growth=min(maxima[1:]) - maxima[0],
        separated_period=q,
        copies=weights,
        read_line_total_lower_by_pad=sums,
        baseline_warp_lines=counts.totals[4],
    )
    evidence = dict(
        method="mixed_full_cardinality_obstruction",
        active_lane_instances=counts.active,
        baseline_translated_request_sequences=len(counts.shapes),
        full=full,
        V_D="all_positive_pads_fail_zero_allowance_Q",
        H="not_read_only",
        block="all_positive_pads_fail_zero_allowance_Q",
        position="mixed_target_no_allowance_and_full_window_violation",
        exclusive_write="not_pure_write",
    )
    layout = dict(
        pad=0,
        six=counts.totals,
        D=score,
        resource_D=geometry,
        peak_bounds_B=[
            counts.max_read * units.line_bytes,
            maxima[0] * units.line_bytes,
        ],
    )
    return layout, evidence, modulus_bound(counts.max_points)
