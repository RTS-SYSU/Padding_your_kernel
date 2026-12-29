"""dev3 resource geometry, generalized to a finite declaration of alternatives."""

from dataclasses import dataclass
from functools import lru_cache

from .low_bits import peak


@dataclass(frozen=True)
class CacheGeometry:
    """A conditional geometry. No particular device index is assumed."""

    groups: int = 256
    ways: int = 4
    slices: int = 4

    def __post_init__(self):
        if any(
            type(x) is not int or x < 1 for x in (self.groups, self.ways, self.slices)
        ):
            raise ValueError("cache dimensions must be positive integers")
        if self.groups & (self.groups - 1) or self.groups % self.slices:
            raise ValueError(
                "groups must be a power of two and slices must divide groups"
            )

    def data(self):
        return dict(groups=self.groups, ways=self.ways, slices=self.slices)


DEFAULT_CACHE = CacheGeometry()
FIELDS = ("group_mod", "slice_mod", "group_xor", "slice_xor")


@lru_cache(maxsize=16384)
def _segment(values, f):
    """For one band summarize f*peak - length over all contiguous subsets."""
    counts = {}
    tails = {}
    best = prefix = 0
    for i, z in enumerate(values):
        counts[z] = counts.get(z, 0) + 1
        prefix = max(prefix, f * counts[z] - i - 1)
        last, score = tails.get(z, (i - 1, 0))
        score = max(f - 1, score + f - i + last)
        tails[z] = i, score
        best = max(best, score)
    # A best suffix can begin at an interior occurrence of its busiest class.
    counts_back = {}
    suffix = 0
    for length, z in enumerate(reversed(values), 1):
        counts_back[z] = counts_back.get(z, 0) + 1
        suffix = max(suffix, f * counts_back[z] - length)
    return f * max(counts.values()) - len(values), prefix, suffix, best


@lru_cache(maxsize=8192)
def mixed(sequence, k, f):
    """Exact worst excess over contiguous segments, phases and per-band XOR.

    The best resource in each band can be aligned to the same ID. A common
    shift changes a partition only when a label crosses a band boundary.
    For a segment meeting multiple bands the integer score f*peak - length
    adds over their intersections. Floor the maximum score divided by f
    only at the end. This covers short prefixes and masked lanes as well.
    """
    n = len(sequence)
    if n < 2 or f == 1:
        return 0
    phases = {0, *((-z) % k for z in sequence)}
    if f == k and n <= k:
        return max(len({(z + t) // k for z in sequence}) for t in phases) - 1
    values = tuple(z % f for z in sequence)
    best = 0
    parts = set()
    for t in phases:
        bands = [(z + t) // k for z in sequence]
        ends = tuple(j for j in range(1, n) if bands[j] != bands[j - 1]) + (n,)
        if ends in parts:
            continue
        parts.add(ends)
        tail = start = 0
        for end in ends:
            total, prefix, suffix, internal = _segment(values[start:end], f)
            best = max(best, internal, tail + prefix)
            tail = max(suffix, tail + total)
            start = end
    return best // f


def ordered(problem, p):
    """Per-request line translations only. Keep order and true pitch differences."""
    pitch = problem.matrix.width + p
    shapes = set()
    for pts in problem.shapes:
        labels = sorted({(problem.base + r * pitch + c) // problem.q for r, c in pts})
        if labels:
            shapes.add(tuple(y - labels[0] for y in labels))
    return shapes


def physical(problem, p):
    """One common binary guard and one block per declared geometry."""
    geometries = getattr(problem, "geometries", (problem.hardware,))
    shapes = ordered(problem, p)
    v = [problem.score(p)]
    for hw in geometries:
        k, f = hw.groups, hw.slices
        v.extend(max((peak(s, r).excess for s in shapes), default=0) for r in (k, f))
        v.extend(max((mixed(s, k, r) for s in shapes), default=0) for r in (k, f))
    return tuple(v)


def data(vector):
    if len(vector) == 5:
        return dict(zip(("binary", *FIELDS), vector, strict=True))
    return dict(
        binary=vector[0],
        per_geometry=[
            dict(zip(FIELDS, vector[i : i + 4], strict=True))
            for i in range(1, len(vector), 4)
        ],
    )


def no_worse(left, right):
    """Non-strict resource test for distinct layouts (also used by H)."""
    return all(x <= y for x, y in zip(left, right, strict=True))


def canonical(declared):
    """Duplicates or reordering cannot give any declaration an extra vote."""
    if not isinstance(declared, list):
        raise ValueError("geometries must be a list")
    geometries = set()
    for spec in declared:
        if not isinstance(spec, dict) or set(spec) != {"groups", "slices", "ways"}:
            raise ValueError("a geometry requires groups, slices and ways")
        geometries.add(CacheGeometry(**spec))
    return tuple(sorted(geometries, key=lambda x: (x.groups, x.slices, x.ways)))


def dominates(left, right):
    """A reduction of the unbound binary proxy alone cannot justify a new pad."""
    return left[1:] != right[1:] and no_worse(left, right)
