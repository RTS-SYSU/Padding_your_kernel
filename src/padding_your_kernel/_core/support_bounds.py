"""Window bounds from scalar support alone, with no default issue order.

The inputs contain one record for each distinct scalar map. The six counts
for one copy are coefficients, not a claim about emitted instructions.
"""

from dataclasses import dataclass
from math import gcd

from .access_input import MaskedLaunch, parse_description
from .request_geometry import Coefficients, cta_upper
from .grouping import _ctas
from .model import Launch
from .pair_buckets import boundary_gcd
from .parametric import WarpOp, _integer


def _cut_size(groups):
    """A necessary lower bound on the largest union across any handover.

    In any linear extension, consecutive target reads fit one handover.
    After identifying equal non-empty label sets, these transitions connect
    every distinct vertex, also with arbitrary repetitions. A transition
    between distinct vertices uses at least min_size+1 labels. Every disjoint
    component must connect to another component by a disjoint pair.
    """
    sets = set(groups)
    sets.discard(frozenset())
    if not sets:
        return 0, 0
    if len(sets) == 1:
        n = len(next(iter(sets)))
        return n, n
    parent = list(range(len(sets)))
    owner = {}

    def root(a):
        while a != parent[a]:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    sizes = []
    for i, labels in enumerate(sets):
        sizes.append(len(labels))
        for label in labels:
            parent[root(i)] = root(owner.setdefault(label, i))
    minima = {}
    for i, size in enumerate(sizes):
        j = root(i)
        minima[j] = min(size, minima.get(j, size))
    smallest = min(sizes)
    bound = max(max(sizes), smallest + 1)
    if len(minima) > 1:
        bound = max(bound, smallest + max(minima.values()))
    return bound, len(owner)


def _include_block(reads, line, lower, upper):
    """All labels within an actual CTA, never a sum of unbound warp peaks."""
    if not reads:
        return
    for p in range(len(lower)):
        lo, hi = _cut_size(frozenset(op.touched(p, line)) for op in reads)
        lower[p] = max(lower[p], lo * line)
        upper[p] = max(upper[p], hi * line)


def _unaltered_columns(launch):
    return all(
        not any(op.shift("t")) or part.count == 1
        for part in launch.phases
        for op in part.ops
        if op.kind == "ld"
    )


def _request(op, lanes):
    return WarpOp(op.matrix, op.kind, tuple(None if v is None else op.point(*v, 0) for v in lanes))


def _static_blocks(launch, line, lower, upper):
    """The count of t can be omitted exactly when it does not change a load."""
    ops = {op for phase in launch.phases for op in phase.ops if op.kind == "ld"}
    if not ops:
        return
    matrix = next(iter(ops)).matrix
    for cta, _ in _ctas(launch, ops, matrix.words_per_unit(line)):
        accesses = []
        for warp in range(launch.warps):
            lanes = launch.lanes(cta, warp)
            if any(z is not None for z in lanes):
                for op in ops:
                    accesses.append(_request(op, lanes))
        _include_block(accesses, line, lower, upper)


@dataclass(frozen=True)
class RowCover:
    """A full row per thread, divisible line residues, no designated kernel."""

    threads: int
    lanes: int
    columns: int
    words: int

    def full(self, p):
        n, q = self.threads, self.words
        # Every CTA starts on a line. For a gap shorter than a line no
        # *whole* line is skipped. Otherwise row intervals cannot overlap.
        extra = ((n - 1) * p + q - 1) // q if p < q else n - n * gcd(p, q) // q
        return n * (self.columns // q) + extra

    def chain_transition(self, p):
        """A chain has at most one retiring and one entering request per warp.

        In a transition at the end of an aligned line, gcd(p,q) row
        phases per q lanes change label. This maximum is attained in every
        warp, independently of the other warps. Only a countermodel.
        """
        n, q = self.threads, self.words
        g = gcd(p, q)
        return n + n // q * g


def full_rows(launch, matrix, line):
    """Recognise through coordinates and masks only. No read order is inferred."""
    if not isinstance(launch, Launch):
        return None
    reads = {(phase.count, op) for phase in launch.phases for op in phase.ops if op.kind == "ld"}
    if len(reads) != 1:
        return None
    ((count, op),) = reads
    n, ny = launch.block
    q = matrix.words_per_unit(line)
    u = 32
    if (
        (op.row, op.col, op.dr, op.dc) != ("x", "t", 0, 0)
        or ny != 1
        or n % u
        or u % q
        or matrix.base % line
        or launch.domain != (0, matrix.rows, 0, 1)
        or matrix.rows % n
        or count != matrix.width
        or count % q
        or count < 2 * q
    ):
        return None
    return RowCover(n, u, count, q)


def _row_intervals(launch, matrix, line, lower, upper):
    """Exact CTA union for a unit column stride, including clipped warps.

    When the pitch spans at least a line, the cardinality of each read
    equals its active lane count. A nonconstant family then contains an
    edge of size at least min_lanes+1 in every linear extension. Count
    labels by merging row intervals, independent of the number of t's.
    """
    reads = {(phase.count, op) for phase in launch.phases for op in phase.ops if op.kind == "ld"}
    if len(reads) != 1:
        return False
    ((count, op),) = reads
    q = matrix.words_per_unit(line)
    if op.row != "x" or op.col != "t" or matrix.width < q or launch.block[1] != 1:
        return False
    base = matrix.base // matrix.element_bytes
    for cta, _ in _ctas(launch, [op], q):
        groups = [
            [op.point(*xy, 0) for xy in launch.lanes(cta, w) if xy is not None]
            for w in range(launch.warps)
        ]
        sizes = [len(x) for x in groups if x]
        if not sizes:
            continue
        for p in range(len(upper)):
            last, total = -1, 0
            for coords in groups:
                for row, col in coords:
                    start = base + row * (matrix.width + p) + col
                    end = (start + count - 1) // q
                    total += end - max(start // q, last + 1) + 1
                    last = end
            lo = max(max(sizes), min(sizes) + int(total > max(sizes)))
            upper[p] = max(upper[p], total * line)
            lower[p] = max(lower[p], lo * line)
    return True


def _prefix(launch, matrix):
    """Actual absolute positions for an order-independent D containment test.

    Normalised warp groups suffice for cardinalities and bucket width L.
    They cannot certify an origin at address 0 for arbitrary bucket widths.
    Use an unnormalised request for that purpose.
    """
    if isinstance(launch, MaskedLaunch):
        _, steps = next(launch.physical())
    else:
        x, _, y, _ = launch.domain
        nx, ny = launch.block
        cta = (x // nx, y // ny)
        steps = (
            tuple(
                (w, _request(op, launch.lanes(cta, w)))
                for op in part.ops
                for w in range(launch.warps)
            )
            for part in launch.phases
        )
    # Only the first nonempty step is needed as a sufficient certificate.
    # Later operations can never invalidate it.
    for step in steps:
        ops = [op for _, op in step if any(pt is not None for pt in op.coords)]
        if ops:
            return ops
    return []


class Support:
    def __init__(self, parts, units, max_pad):
        launch, m = parse_description(parts)
        if not _integer(max_pad) or m.base + m.rows * (m.width + max_pad) * m.element_bytes > 2**64:
            raise ValueError("invalid padding or allocation size")
        units.validate(m.element_bytes, units.line_bytes)
        self.units, self.launch, self.matrix = units, launch, m
        self.max_pad = max_pad
        line = units.line_bytes
        q = m.words_per_unit(line)
        n = min(2 * q, max_pad + 1)
        floors, tops = [0] * n, [0] * n
        self.row = full_rows(launch, m, line)
        if isinstance(launch, MaskedLaunch):
            counter = Coefficients(m, units)
            for steps, copies in launch.representatives(line):
                ops = [event for step in steps for event in step]
                counter.add_block(ops, copies)
                _include_block([op for _, op in ops if op.kind == "ld"], line, floors, tops)
            method = "cta_label_cut"
        else:
            counter = Coefficients.rectangular(launch, m, units)
            if self.row:
                row = self.row
                # Warp boundaries align with a cache line at every pitch.
                # Thus two different warps use disjoint labels. Some
                # consecutive pair must cross between warps, unless only
                # one exists, in which case at least two sets are distinct.
                for p in range(n):
                    g = gcd(p, q)
                    floors[p] = (
                        2 * row.lanes if row.threads > row.lanes else row.lanes + row.lanes // q * g
                    ) * line
                    tops[p] = row.full(p) * line
                method = "row_partition_cut"
            elif _unaltered_columns(launch):
                _static_blocks(launch, line, floors, tops)
                method = "cta_label_cut"
            elif _row_intervals(launch, m, line, floors, tops):
                method = "row_interval_cut"
            else:
                tops = cta_upper(launch, m, line, n)
                method = "request_to_cta_box"
        self.method = method
        self.warps = counter.warps
        self.a = counter.table(max_pad)
        self.indices = [p if p < q else q + p % q for p in range(max_pad + 1)]
        self.shape = []
        self.one, self.lower, self.ceiling, self.largest, self.consecutive = [], [], [], [], []
        # Whole-line translation of a request preserves every difference
        # of label IDs. This reduction is only for a *single* operation.
        coords = set()
        for op in self.warps:
            points = set(op.coords) - {None}
            if not points:
                continue
            r, c = min(points)
            coords.add((op.kind, tuple(sorted((x - r + r % q, y - c + c % q) for x, y in points))))
        self.shape = sorted(coords)
        for p in range(max_pad + 1):
            counts = [(k, labels) for k, labels in self.labels(p)]
            read = max((len(z) for kind, z in counts if kind == "ld"), default=0) * line
            self.one.append(read)
            self.largest.append(max((len(z) for _, z in counts), default=0))
            self.consecutive.append(all(z[-1] - z[0] + 1 == len(z) for _, z in counts))
            i = self.indices[p]
            self.lower.append(max(read, floors[i]))
            self.ceiling.append(tops[i])
            if self.lower[-1] > self.ceiling[-1]:
                raise ArithmeticError("empty handover interval")
        self.starts = _prefix(launch, m)
        self._gcd = {}

    def pair_gcd(self, p):
        if p not in self._gcd:
            self._gcd[p] = boundary_gcd(self, p)
        return self._gcd[p]

    def labels(self, p):
        m = self.matrix
        base, q = m.base // m.element_bytes, m.words_per_unit(self.units.line_bytes)
        for kind, coords in self.shape:
            yield kind, sorted({(base + x * (m.width + p) + y) // q for x, y in coords})

    def prefix_lengths(self):
        line = self.units.line_bytes
        out = []
        for p in range(self.max_pad + 1):
            best = 0
            for op in self.starts:
                labels = op.touched(p, line)
                k = 0
                while k in labels:
                    k += 1
                best = max(best, k)
            out.append(best)
        return out
