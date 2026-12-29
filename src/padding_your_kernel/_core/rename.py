"""Preserve whole-address incidence AND byte offset, without fitting a mapping."""

from math import gcd

from .access_input import MaskedLaunch, parse_description
from .scalar_maps import grouped


def _description(cfg):
    part = grouped(
        {
            k: cfg[k]
            for k in ("block", "grid", "matrix", "domain", "accesses")
            if k in cfg
        }
    )
    m = part["matrix"] = dict(part["matrix"])
    if isinstance(b := m.get("base"), str):
        m["base"] = int(b, 16 if b.lower().startswith("0x") else 10)
    return parse_description(part)


def _rows(launch):
    """Stream (row, min column, max column). No filling holes within a row."""
    x0, x1, y0, y1 = launch.domain
    if not isinstance(launch, MaskedLaunch):
        for phase in launch.phases:
            for op in phase.ops:
                a, left = op.point(x0, y0, 0)
                b, right = op.point(x1 - 1, y1 - 1, phase.count - 1)
                if op.row == op.col and isinstance(op.row, str):
                    for r in range(a, b + 1):
                        yield r, left + r - a, left + r - a
                else:
                    for r in range(a, b + 1):
                        yield r, left, right
        return
    nx, ny = launch.block
    for by in range(y0 // ny, (y1 - 1) // ny + 1):
        for bx in range(x0 // nx, (x1 - 1) // nx + 1):
            for step in launch.steps(bx, by):
                for _, op in step:
                    for p in op.coords:
                        if p is not None:
                            yield p[0], p[1], p[1]


def _universal(m, p, q, g):
    """All matrix cells, including unvisited cells. Only positive certificates."""
    u = m.words_per_unit(g)
    if m.rows <= 1 or p == q:
        return True
    if (p - q) % u:
        return False
    pad = min(p, q)
    if pad >= u - 1:
        return True
    pitch = m.width + pad
    off = m.base // m.element_bytes
    # Distance between the last cell and the beginning of the next row
    # is pad+1. The phase of the latter repeats after u/gcd(u,pitch).
    return all(
        (off + pitch * r) % u <= pad
        for r in range(1, 1 + min(m.rows - 1, u // gcd(u, pitch)))
    )


def relabel(cfg, pads, sector, line):
    """Check all load AND store occurrences of the selected object.

    At equal offsets, a translation by a nonzero row-dependent integral
    number of units separates all distinct active rows at the larger pitch.
    Thus only inter-row collisions at the smaller pitch need checking.
    """
    launch, m = _description(cfg)
    p, q = pads
    results = {}
    pending = set()
    for g in sorted({sector, line}):
        if _universal(m, p, q, g):
            results[g] = dict(equivalent=True, proof="all_cells", bytes=g)
        else:
            pending.add(g)
    extrema = {}
    if pending:
        for r, left, right in _rows(launch):
            for g in tuple(sorted(pending)):
                if (q - p) * r * m.element_bytes % g:
                    results[g] = dict(
                        equivalent=False,
                        proof="offset_changed",
                        bytes=g,
                        coordinate=[r, left],
                        offsets=[
                            (m.base + m.element_bytes * (r * (m.width + t) + left)) % g
                            for t in pads
                        ],
                    )
                    pending.remove(g)
            if not pending:
                break
            lo, hi = extrema.get(r, (left, right))
            extrema[r] = min(lo, left), max(hi, right)
    if pending:
        ordered = sorted(extrema)
        for g in sorted(pending):

            def label(r, c, t):
                return (m.base + m.element_bytes * (r * (m.width + t) + c)) // g

            for a, b in zip(ordered, ordered[1:]):
                x, y = extrema[a][1], extrema[b][0]
                flags = [label(a, x, t) == label(b, y, t) for t in pads]
                if flags[0] != flags[1]:
                    results[g] = dict(
                        equivalent=False,
                        proof="sharing_changed",
                        bytes=g,
                        coordinates=[[a, x], [b, y]],
                        shared=flags,
                    )
                    break
            else:
                results[g] = dict(
                    equivalent=True, proof="touched_rows", bytes=g, rows=len(ordered)
                )
    return dict(sector=results[sector], line=results[line])
