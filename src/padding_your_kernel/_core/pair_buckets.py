"""Exact all-partition comparison for requests of at most two adjacent tags.

For K>=2, a pair [z-1,z] is split exactly when the bucket width in
lines divides z. Thus D=0 iff that width divides the GCD of all such z.
For K=1 every D is zero. A single tag contributes no constraint.
"""

from itertools import product
from math import gcd

from .grouping import _blocks, _runs
from .model import Launch


def _classes(launch, op, count, pitch, q):
    """Representative CTA, t and whole-line displacements of repeated classes.

    Only indices strictly inside both launch boundaries are compressed.
    All copies preserve masks, translating every label by the same integer.
    """
    bx, by = launch.block
    x0, x1, y0, y1 = launch.domain

    def axis(key, size, start, stop):
        r, c = op.shift(key)
        jump = (r * pitch + c) * size
        period = q // gcd(jump, q)
        samples = _blocks(start, stop, size, period) if key != "t" else _runs(start, stop, period)
        for pos, n in samples:
            yield pos, jump * period // q if n > 1 else 0

    for (x, dx), (y, dy), (t, dt) in product(
        axis("x", bx, x0, x1), axis("y", by, y0, y1), axis("t", 1, 0, count)
    ):
        yield (x, y), t, gcd(dx, dy, dt)


def boundary_gcd(obj, p):
    """All effective, absolute right endpoints. None means outside the lemma."""
    if obj.largest[p] <= 1:
        return 0
    if not (obj.largest[p] == 2 and obj.consecutive[p]):
        return None
    if not isinstance(obj.launch, Launch):
        return None
    m = obj.matrix
    pitch = m.width + p
    q = m.words_per_unit(obj.units.line_bytes)
    base = m.base // m.element_bytes
    g = 0
    for part in obj.launch.phases:
        for op in part.ops:
            for cta, t, shift in _classes(obj.launch, op, part.count, pitch, q):
                for w in range(obj.launch.warps):
                    pts = (op.point(*xy, t) for xy in obj.launch.lanes(cta, w) if xy is not None)
                    tags = {(base + r * pitch + c) // q for r, c in pts}
                    if len(tags) > 1:
                        a, b = sorted(tags)
                        if b != a + 1:
                            raise ArithmeticError("nonconsecutive tags in the two-line class")
                        # GCD of an arithmetic progression equals the GCD
                        # of the first term and the common difference.
                        g = gcd(g, b, shift)
                        if g == 1:
                            return 1
    if g == 0:
        raise ArithmeticError("two-line class has no active pair")
    return g
