"""Reference model of naturally aligned scalar instructions on pitched matrices.

The caller supplies thread coordinates, predicates, instruction order and
multiplicities. No trace, timing, cache state or production selector is used.
"""
from collections import Counter
from dataclasses import dataclass
from typing import NamedTuple


def _integer(value, minimum=0):
    return type(value) is int and value >= minimum


@dataclass(frozen=True)
class Granularity:
    """Byte intervals used by V and D, independent of warp width and measurements."""
    sector_bytes: int = 32
    line_bytes: int = 128

    def __post_init__(self):
        if not (_integer(self.sector_bytes, 1) and _integer(self.line_bytes, 1)
                and self.line_bytes % self.sector_bytes == 0):
            raise ValueError("sector and line sizes must be positive integers, sector must divide line")

    def validate(self, element_bytes, bucket=None):
        if bucket is None:
            bucket = self.line_bytes
        if (not _integer(element_bytes, 1) or self.sector_bytes % element_bytes
                or not _integer(bucket, 1) or bucket % self.line_bytes):
            raise ValueError("expected element_bytes | sector_bytes | line_bytes | bucket_bytes")


DEFAULT_UNITS = Granularity()


def warp_xy(block, cta=(0, 0), warp=0):
    """Global (x, y) for the lanes of one 2-D CUDA warp, before predication."""
    bx, by = block
    cx, cy = cta
    if not (_integer(bx, 1) and _integer(by, 1) and bx*by <= 1024
            and all(_integer(v) for v in (cx, cy, warp)) and warp*32 < bx*by):
        raise ValueError("invalid block, CTA or warp index")
    return tuple((cx*bx + t % bx, cy*by + t//bx)
                 for t in range(32*warp, min(32*(warp+1), bx*by)))


@dataclass(frozen=True)
class Matrix:
    """One allocation. Base is in bytes, width and pad are in elements."""
    name: str
    rows: int
    width: int
    base: int = 0
    element_bytes: int = 4

    def __post_init__(self):
        if not (isinstance(self.name, str) and self.name and _integer(self.rows, 1)
                and _integer(self.width, 1) and _integer(self.base)
                and _integer(self.element_bytes, 1) and self.element_bytes in (1, 2, 4, 8)
                and self.base % self.element_bytes == 0):
            raise ValueError("invalid scalar matrix or misaligned base")

    def words_per_unit(self, unit):
        if not _integer(unit, 1) or unit % self.element_bytes:
            raise ValueError("unit must contain whole elements")
        return unit//self.element_bytes

    def op(self, kind, lanes, mapping):
        """Map each (x,y) to (row,col) or None, preserving inactive lane slots."""
        return WarpOp(self, kind, tuple(mapping(x, y) for x, y in lanes))

    def check_positions(self, coords):
        for pos in coords:
            if pos is not None and not (
                isinstance(pos, tuple) and len(pos) == 2
                and _integer(pos[0]) and pos[0] < self.rows
                and _integer(pos[1]) and pos[1] < self.width
            ):
                raise ValueError("active lane outside logical matrix")


@dataclass(frozen=True)
class WarpOp:
    """One dynamic LD or ST, never a union of multiple instructions."""
    matrix: Matrix
    kind: str
    coords: tuple[tuple[int, int] | None, ...]

    def __post_init__(self):
        if self.kind not in ("ld", "st") or not isinstance(self.coords, tuple) or not 1 <= len(self.coords) <= 32:
            raise ValueError("expected one scalar ld/st with 1..32 lane slots")
        self.matrix.check_positions(self.coords)

    def units(self, pad, unit=DEFAULT_UNITS.sector_bytes):
        """Address interval ID per lane. Distinct IDs give this instruction's count."""
        if not _integer(pad):
            raise ValueError("pad must be a nonnegative integer")
        m = self.matrix
        q = m.words_per_unit(unit)
        a, pitch = m.base//m.element_bytes, m.width + pad
        return tuple(None if pos is None else (a+pos[0]*pitch+pos[1])//q for pos in self.coords)

    def touched(self, pad, unit=DEFAULT_UNITS.sector_bytes):
        return set(self.units(pad, unit)) - {None}


class Requests(NamedTuple):
    ld: int
    st: int


class RequestProfile:
    """Exact counts for a fixed multiset of instructions on ONE allocation.

    Sort distinct logical positions. A new unit begins at the first address
    and at each gap that reaches or passes the next unit boundary. Logical
    order is physical order for every nonnegative pad.
    """
    def __init__(self, matrix, unit=DEFAULT_UNITS.sector_bytes):
        self.matrix = matrix
        self.q = matrix.words_per_unit(unit)
        self._fixed = Counter()
        self._gaps = Counter()

    def add(self, op, copies=1):
        """copies is a proven multiplicity of identical request counts for all pads."""
        if op.matrix != self.matrix or not _integer(copies, 1):
            raise ValueError("different allocation or invalid multiplicity")
        self._accumulate(op.kind, op.coords, copies)

    def add_group(self, kind, coords, copies=1):
        """Count a fixed union of positions once. Use a separate profile for each grouping."""
        if kind not in ("ld", "st") or not _integer(copies, 1):
            raise ValueError("invalid group or multiplicity")
        coords = tuple(coords)
        self.matrix.check_positions(coords)
        self._accumulate(kind, coords, copies)

    def _accumulate(self, kind, coords, copies):
        positions = sorted(set(coords) - {None})
        if not positions:
            return
        m, q = self.matrix, self.q
        self._fixed[kind] += copies
        for (r, c), (s, d) in zip(positions, positions[1:]):
            gap = (s-r)*m.width + d-c
            if gap >= q:
                self._fixed[kind] += copies
            else:
                phase = (m.base//m.element_bytes + r*m.width + c) % q
                self._gaps[kind, phase, r % q, gap, s-r] += copies

    def requests(self, pad):
        if not _integer(pad):
            raise ValueError("pad must be a nonnegative integer")
        result = self._fixed.copy()
        for (kind, phase, row, gap, dr), count in self._gaps.items():
            if (phase + row*pad) % self.q + gap + dr*pad >= self.q:
                result[kind] += count
        return Requests(result["ld"], result["st"])

    def first_minimum(self, max_pad):
        """Smallest minimizer of ld+st unit counts only. No performance decision."""
        if not _integer(max_pad):
            raise ValueError("max_pad must be a nonnegative integer")
        # Adding q preserves phases and can only split a cross-row group.
        return min(range(min(max_pad+1, self.q)), key=lambda p: sum(self.requests(p)))
