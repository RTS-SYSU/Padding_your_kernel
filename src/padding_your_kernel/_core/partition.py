"""Exact equivalence of the unit labels on every active logical coordinate.

All inputs are sets of coordinates on one scalar allocation. Issue order and
multiplicity can be arbitrary but must be the same under the two layouts.
"""
from heapq import merge
from itertools import chain

from .parametric import _integer


def _image(op, count, domain):
    """Sorted, closed logical row runs of a single projection."""
    x0, x1, y0, y1 = domain
    r, c = op.point(x0, y0, 0)
    end, right = op.point(x1-1, y1-1, count-1)
    for i in range(r, end+1):
        if op.row == op.col:
            yield i, c+i-r, c+i-r
        else:
            yield i, c, right


def _union(runs):
    """Coalesce sorted overlapping or adjacent runs, without filling holes."""
    prev = None
    for r, a, b in runs:
        if prev and r == prev[0] and a <= prev[2]+1:
            prev = (r, prev[1], max(b, prev[2]))
        else:
            if prev:
                yield prev
            prev = (r, a, b)
    if prev:
        yield prev


def _partition(m, pad, unit, runs):
    """Compare adjacent *distinct* coordinates in logical order in O(runs).

    Each layout partitions this order into consecutive groups. Equivalence
    of all pairs of dynamic accesses reduces to equality of the boundaries.
    """
    q = m.words_per_unit(unit)
    base = m.base // m.element_bytes
    points = split = joined = common = 0
    first_split = first_join = last = None
    old_end = new_end = None
    for row, a, b in runs:
        x = base + row*m.width
        y = x + row*pad
        # The preceding gap may span holes or padding, or share a unit.
        if last is not None:
            old = old_end != (x+a)//q
            new = new_end != (y+a)//q
            if old and new:
                common += 1
            elif new:
                split += 1
                if first_split is None:
                    first_split = [last, [row, a]]
            elif old:
                joined += 1
                if first_join is None:
                    first_join = [last, [row, a]]
        # Within a dense run the two boundary sequences are either identical
        # or disjoint because both are arithmetic progressions with period q.
        old_end, new_end = (x+b)//q, (y+b)//q
        old_cuts, new_cuts = old_end-(x+a)//q, new_end-(y+a)//q
        if (y-x) % q == 0:
            common += old_cuts
        else:
            joined += old_cuts
            split += new_cuts
            if new_cuts and first_split is None:
                k = a + q - (y+a) % q
                first_split = [[row, k-1], [row, k]]
            if old_cuts and first_join is None:
                k = a + q - (x+a) % q
                first_join = [[row, k-1], [row, k]]
        last = [row, b]
        points += b-a+1
    if not points:
        raise ValueError("no active target positions")
    return dict(points=points, units=[1+common+joined, 1+common+split],
                same_partition=split == joined == 0,
                adjacent_split=split, adjacent_join=joined,
                first_split=first_split, first_join=first_join)


def _by_kind(matrix, pad, kinds, runs, flows):
    if not _integer(pad):
        raise ValueError("invalid pad")
    groups = {k: (k,) for k in kinds}
    if len(kinds) > 1:
        groups["combined"] = tuple(kinds)
    result = {}
    for key, group in groups.items():
        result[key] = {}
        for g in (32, 128):
            data = _partition(matrix, pad, g, _union(runs(group)))
            if key != "combined":
                flow = flows[key][str(g)]
                if data["units"] != [flow[s]["unique"] for s in ("baseline", "candidate")]:
                    raise ValueError("boundary counts disagree with footprint")
            result[key][str(g)] = data
    return result


def projections(launch, matrix, pad, flows):
    """Stream the exact coordinate image of rectangular launch projections."""
    def runs(group):
        return merge(*(_image(op, phase.count, launch.domain)
                       for phase in launch.phases for op in phase.ops
                       if op.matrix == matrix and op.kind in group))
    return _by_kind(matrix, pad, sorted(flows), runs, flows)


def coordinates(matrix, pad, intervals, flows):
    """The masked adapter already retained compressed active row runs."""
    def runs(group):
        return sorted(chain.from_iterable(intervals[k] for k in group))
    return _by_kind(matrix, pad, sorted(flows), runs, flows)
