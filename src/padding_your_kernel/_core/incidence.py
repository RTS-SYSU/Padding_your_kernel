"""Streams of logical requests and full CTA coordinates for the selection proofs."""
from itertools import product
from .access_input import MaskedLaunch
from .grouping import read_classes


def _runs(op, count, step):
    """Emit (first t, multiplicity) with the same sectors at all tested pads."""
    if op.row != "t":
        if op.col != "t":
            yield 0, count
            return
        if step > 1:
            t = 0
            while t < count:
                length = min(count-t, step-(t+op.dc) % step)
                yield t, length
                t += length
            return
    for t in range(count):
        yield t, 1


def blocks(obj, step):
    """CTA and request representatives for local position proofs only.

    step > 1 requires alignment of the base, width and every active pitch
    to that sector. Each run is a multiplicity, never a merged request.
    """
    launch = obj.launch
    if isinstance(launch, MaskedLaunch):
        for block, copies, requests in obj.masked_incidence:
            yield block, copies, ((w, op.kind, op.coords, n) for (w, op), n in requests.items())
        return

    def rows(block):
        for w in range(launch.warps):
            lanes = launch.lanes(block, w)
            if not any(xy is not None for xy in lanes):
                continue
            for phase in launch.phases:
                for op in phase.ops:
                    for t, count in _runs(op, phase.count, step):
                        coords = tuple(op.point(*xy, t) if xy is not None else None for xy in lanes)
                        yield w, op.kind, coords, count

    ops = [op for phase in launch.phases for op in phase.ops]
    for block, copies in read_classes(launch, obj.matrix, ops, obj.line):
        yield block, copies, rows(block)


def request_growth(obj, p):
    """Count original multiplicities, including increases obscured by a total."""
    index = obj.index(p)
    if obj.requests.pointwise(index):
        return {k: dict(requests=0, max_extra=0) for k in ("sectors", "lines")}
    out = {}
    for i, unit in enumerate(("sectors", "lines")):
        count = extra = 0
        for (_, _, _, seq), copies in obj.requests.table.items():
            delta = seq[index][i] - seq[0][i]
            if delta > 0:
                count += copies
                extra = max(extra, delta)
        out[unit] = dict(requests=count, max_extra=extra)
    return out


def original(launch):
    """Stream (CTA, requests), requests are (kind, coordinates, extent, signed step).
    For rectangular coordinates, the inner index has one affine shift per lane.
    """
    if isinstance(launch, MaskedLaunch):
        for block, steps in launch.physical():
            yield (
                block,
                (
                    (op.kind, tuple(x for x in op.coords if x is not None), 1, (0, 0))
                    for step in steps
                    for _, op in step
                ),
            )
    else:

        def parts(block):
            for w in range(launch.warps):
                lanes = tuple(z for z in launch.lanes(block, w) if z is not None)
                if lanes:
                    for phase in launch.phases:
                        for op in phase.ops:
                            yield (
                                op.kind,
                                tuple(op.point(*xy, 0) for xy in lanes),
                                phase.count,
                                op.shift("t"),
                            )

        for y, x in product(range(launch.grid[1]), range(launch.grid[0])):
            yield (x, y), parts((x, y))
