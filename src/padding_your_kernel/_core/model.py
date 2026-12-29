"""Declarative inputs for one scalar launch. No device, policy or measured data."""
from dataclasses import dataclass

from .parametric import Matrix, WarpOp, _integer, warp_xy


@dataclass(frozen=True)
class Access:
    """One instruction. Indices use x, y, phase-local t or a constant, plus offsets."""
    matrix: Matrix
    kind: str
    row: int | str
    col: int | str
    dr: int = 0
    dc: int = 0

    def __post_init__(self):
        if not isinstance(self.matrix, Matrix) or self.kind not in ("ld", "st"):
            raise ValueError("expected a matrix and scalar ld/st")
        if not all(_integer(i) or i in ("x", "y", "t") for i in (self.row, self.col)):
            raise ValueError("expected x, y, t or a nonnegative constant")
        if type(self.dr) is not int or type(self.dc) is not int:
            raise ValueError("expected integer offsets")

    def point(self, x, y, t):
        axes = {"x": x, "y": y, "t": t}
        return axes.get(self.row, self.row)+self.dr, axes.get(self.col, self.col)+self.dc

    def shift(self, axis):
        return self.row == axis, self.col == axis


@dataclass(frozen=True)
class Phase:
    """Repeat a logical step. Empty steps are significant for the read window."""
    count: int
    ops: tuple[Access, ...]

    def __post_init__(self):
        if not (_integer(self.count, 1) and isinstance(self.ops, tuple)
                and all(isinstance(op, Access) for op in self.ops)):
            raise ValueError("expected positive step count and a tuple of accesses")


@dataclass(frozen=True)
class Launch:
    """All phases use the same half-open active rectangle (x0,x1,y0,y1).

    Logical order is not an assertion about machine instruction scheduling.
    Different matrix names represent independent allocations.
    """
    block: tuple[int, int]
    grid: tuple[int, int]
    domain: tuple[int, int, int, int]
    phases: tuple[Phase, ...]

    def __post_init__(self):
        if not all(isinstance(v, tuple) and len(v)==n and all(_integer(x, low) for x in v)
                   for v,n,low in ((self.grid,2,1),(self.block,2,1),(self.domain,4,0))):
            raise ValueError("invalid launch coordinates")
        x0,x1,y0,y1 = self.domain
        bx,by = self.block
        if not (bx*by <= 1024 and x0 < x1 <= self.grid[0]*bx and y0 < y1 <= self.grid[1]*by):
            raise ValueError("invalid block or active rectangle outside grid")
        if not isinstance(self.phases, tuple) or not all(isinstance(p,Phase) for p in self.phases):
            raise ValueError("expected an ordered tuple of phases")
        seen = {}
        for phase in self.phases:
            for op in phase.ops:
                m = op.matrix
                if seen.setdefault(m.name,m) != m:
                    raise ValueError("one matrix name must identify one allocation")
                # All index projections are monotone on this product domain.
                m.check_positions((op.point(x0,y0,0), op.point(x1-1,y1-1,phase.count-1)))
        if not seen:
            raise ValueError("no active instructions")

    @property
    def matrices(self):
        return {op.matrix.name: op.matrix for phase in self.phases for op in phase.ops}

    @property
    def warps(self):
        return (self.block[0]*self.block[1]+31)//32

    def lanes(self, cta, warp):
        if not (isinstance(cta,tuple) and len(cta)==2 and
                all(_integer(i) and i < n for i,n in zip(cta,self.grid))):
            raise ValueError("CTA outside launch grid")
        x0,x1,y0,y1 = self.domain
        return tuple((x,y) if x0 <= x < x1 and y0 <= y < y1 else None
                     for x,y in warp_xy(self.block,cta,warp))

    def steps(self, cta, warp):
        """Uncompressed path of one warp, with lane masks and empty steps intact."""
        lanes = self.lanes(cta,warp)
        for phase in self.phases:
            for t in range(phase.count):
                yield tuple(WarpOp(op.matrix,op.kind,tuple(
                    op.point(*lane,t) if lane is not None else None for lane in lanes
                )) for op in phase.ops)
