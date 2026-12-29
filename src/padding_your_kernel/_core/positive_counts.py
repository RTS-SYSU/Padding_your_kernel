"""Check which V comparisons survive unknown positive request multiplicities.

Repeats refer to identical lane-address groups, with fixed LD/ST direction.
Per-thread support and the worst per-request D are then unchanged. This code
makes no inference about the read order or actual instruction counts.
"""

from collections import Counter


def signatures(obj):
    """Group by contribution to every candidate's two warp counts.

    The counter is used for internal consistency only. The subsequent proof
    allows each group to carry an arbitrary strictly positive weight.
    """
    m = obj.matrix
    q = m.words_per_unit(obj.units.line_bytes)
    s = m.words_per_unit(obj.units.sector_bytes)
    base = m.base // m.element_bytes
    shapes = Counter()
    for op, multiplicity in obj.warps.items():
        pts = set(op.coords) - {None}
        if not pts:
            continue
        r, c = min(pts)
        dr, dc = r // q * q, c // q * q
        shape = tuple(sorted((x - dr, y - dc) for x, y in pts))
        shapes[op.kind, shape] += multiplicity

    def counts(shape, p):
        words = [base + x * (m.width + p) + y for x, y in shape]
        return len({w // s for w in words}), len({w // q for w in words})

    result = Counter()
    for (kind, shape), n in shapes.items():
        result[kind, tuple(counts(shape, p) for p in range(len(obj.a)))] += n
    reproduce(obj, result)
    return result


def reproduce(obj, groups):
    """Fail if grouped contributions do not reproduce each of the four totals."""
    for i, a in enumerate(obj.a):
        for j, kind in enumerate(("ld", "st")):
            got = tuple(
                sum(n * row[i][k] for (d, row), n in groups.items() if d == kind) for k in (0, 1)
            )
            if got != (a[j], a[4 + j]):
                raise ArithmeticError("weighted signatures do not reproduce request geometry")
