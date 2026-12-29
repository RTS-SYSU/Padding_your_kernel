"""Exact comparison of like-for-like read subsets within each CTA.

This stronger property implies the cardinality envelope. A violating subset
is a sensitivity witness, not a sufficient reason to discard the layout.
No ordering, adjacency, reserved capacity or outstanding depth is assumed.
"""

from collections import Counter, defaultdict

from .access_input import MaskedLaunch
from .grouping import read_classes


def _components(groups):
    """Split by shared baseline lines. Cross-component new sharing only helps."""
    owner = {}
    parent = list(range(len(groups)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, old in enumerate(groups):
        for label in old:
            j = owner.setdefault(label, i)
            parent[root(i)] = root(j)
    components = {}
    for i, pair in enumerate(groups.items()):
        components.setdefault(root(i), []).append(pair)
    return components.values()


def _incidence(component, side):
    """Labels used by exactly the same requests contribute equally to every window."""
    uses = defaultdict(list)
    for i, pair in enumerate(component):
        for label in pair[side]:
            uses[label].append(i)
    return Counter(tuple(indices) for indices in uses.values())


def _closed_unions(component):
    """One check per reachable old union, with all requests it contains.

    Keep the maximal image for each old union after each prefix. The union
    of two images for the same old labels is attainable by taking both
    windows. This dynamic program can still be exponential in one component.
    """
    reachable = {frozenset(): frozenset()}
    for old, new in component:
        for labels, image in tuple(reachable.items()):
            key = labels | old
            value = image | new | reachable.get(key, frozenset())
            if len(value) > len(key):
                return len(key), len(value)
            reachable[key] = value
    return None


def _violation(pairs):
    """Return the line counts of a violating window in this CTA, if one exists."""
    groups = {}
    for old, new in pairs:
        image = groups.setdefault(old, set())
        image.update(new)
        if len(image) > len(old):
            return len(old), len(image)
    for part in _components(groups):
        if len(part) == 1:
            continue
        old_size = len(set().union(*(a for a, _ in part)))
        new_size = len(set().union(*(b for _, b in part)))
        if new_size > old_size:
            return old_size, new_size
        if new_size <= min(len(a) for a, _ in part):
            continue
        # Line relabelings of large connected sets need no subset expansion.
        if _incidence(part, 1) <= _incidence(part, 0):
            continue
        witness = _closed_unions(part)
        if witness is not None:
            return witness
    return None


def _pairs(launch, cta, reads, base, width, q, pad):
    for warp in range(launch.warps):
        lanes = [v for v in launch.lanes(cta, warp) if v is not None]
        if not lanes:
            continue
        for length, op in reads:
            coords = {op.point(*lane, 0) for lane in lanes}
            dr, dc = op.shift("t")
            starts = [(base + i * width + j, i * pad) for i, j in coords]
            for t in range(length if dr or dc else 1):
                delta = t * (dr * width + dc)
                old = frozenset((v + delta) // q for v, _ in starts)
                new = frozenset((v + delta + shift + t * dr * pad) // q for v, shift in starts)
                yield old, new


def violation(launch, matrix, line, masked_reads, pad):
    """A positive witness refutes pointwise dominance. It need not maximize the excess."""
    q = matrix.words_per_unit(line)
    base = matrix.base // matrix.element_bytes
    if not pad or matrix.rows == 1 or base % q == matrix.width % q == pad % q == 0:
        return None
    if isinstance(launch, MaskedLaunch):
        for block in masked_reads:
            witness = _violation(
                (frozenset(op.touched(0, line)), frozenset(op.touched(pad, line))) for op in block
            )
            if witness is not None:
                return witness
        return None
    reads = [(phase.count, op) for phase in launch.phases for op in phase.ops if op.kind == "ld"]
    if reads:
        ops = tuple(op for _, op in reads)
        for cta, _ in read_classes(launch, matrix, ops, line, pad):
            witness = _violation(_pairs(launch, cta, reads, base, matrix.width, q, pad))
            if witness is not None:
                return witness
    return None
