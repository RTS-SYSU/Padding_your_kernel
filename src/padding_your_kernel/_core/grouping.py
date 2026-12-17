"""Exact group reductions for the rectangular index projections in model.py.

A range may be shortened only when translating its index translates EVERY
member of a group equally. The translation must preserve the required phase.
"""
from collections import Counter
from itertools import product
from math import gcd

from .parametric import RequestProfile, WarpOp
from .unified import Geometry


def _period(ops, axis, words, step=1):
    shifts = {op.shift(axis) for op in ops}
    if len(shifts) != 1:
        return None  # relative positions can change, including sector sharing
    return words//gcd(words,step) if any(shifts.pop()) else 1


def _runs(lo, hi, period):
    """One representative and its multiplicity per phase in [lo,hi)."""
    n = period or (hi-lo)
    for i in range(lo, min(hi,lo+n)):
        yield i, 1+(hi-i-1)//n


def _blocks(lo, hi, size, period):
    # Keep both boundaries even when one happens to be an unmasked CTA.
    left, right = lo//size, (hi-1)//size
    yield left, 1
    if left < right:
        yield from _runs(left+1,right,period)
        yield right, 1


def _ctas(launch, ops, words):
    x0,x1,y0,y1 = launch.domain
    bx,by = launch.block
    xs = _blocks(x0,x1,bx,_period(ops,"x",words,bx))
    ys = _blocks(y0,y1,by,_period(ops,"y",words,by))
    for (x,n),(y,m) in product(xs,ys):
        yield (x,y), n*m


def _normalized(op, points, words):
    # This synthetic representative is used only for per-instruction counts
    # and the bucket excess. Shifting by whole buckets merely rotates labels.
    r0,c0 = (min(p[i] for p in points if p is not None)//words*words for i in (0,1))
    return WarpOp(op.matrix,op.kind,tuple((p[0]-r0,p[1]-c0) if p is not None else None
                                         for p in points))


def warp_groups(launch, matrix):
    """Instruction multiplicities preserving sector, line and D statistics."""
    # Match concentration.refine's 256 B default. Both 128 and 32 must divide it.
    words = matrix.words_per_unit(256)
    groups = Counter()
    for phase in launch.phases:
        for op in phase.ops:
            if op.matrix != matrix:
                continue
            origins = Counter()
            for cta,n in _ctas(launch,[op],words):
                for w in range(launch.warps):
                    lanes = launch.lanes(cta,w)
                    if any(point is not None for point in lanes):
                        coords = tuple(op.point(*lane,0) if lane is not None else None for lane in lanes)
                        origins[_normalized(op,coords,words)] += n
            rt,ct = op.shift("t")
            for t,m in _runs(0,phase.count,_period([op],"t",words)):
                for first,n in origins.items():
                    coords = tuple((p[0]+rt*t,p[1]+ct*t) if p is not None else None
                                   for p in first.coords)
                    groups[_normalized(op,coords,words)] += n*m
    return groups


def _thread_profile(launch, matrix):
    """A union per (thread, direction), including all phases of that thread."""
    profile = RequestProfile(matrix)
    x0,x1,y0,y1 = launch.domain
    q = matrix.words_per_unit(32)
    for kind in ("ld","st"):
        ops = {}
        for phase in launch.phases:
            for op in phase.ops:
                if op.matrix == matrix and op.kind == kind:
                    # Same projections restart at t=0 in every phase.
                    ops[op] = max(ops.get(op,0),phase.count if any(op.shift("t")) else 1)
        if not ops:
            continue
        xs = _runs(x0,x1,_period(ops,"x",q))
        ys = _runs(y0,y1,_period(ops,"y",q))
        for (x,n),(y,m) in product(xs,ys):
            points = (op.point(x,y,t) for op,end in ops.items() for t in range(end))
            profile.add_group(kind,points,n*m)
    return profile


def _read_windows(launch, matrix):
    """Single and adjacent logical step unions. Multiplicity is irrelevant to max."""
    q = matrix.words_per_unit(128)
    phases = [(phase.count, tuple(op for op in phase.ops if op.matrix==matrix and op.kind=="ld"))
              for phase in launch.phases]
    reads = {op for _,ops in phases for op in ops}
    if not reads:
        return
    for cta,_ in _ctas(launch,reads,q):
        active = [lane for w in range(launch.warps) for lane in launch.lanes(cta,w) if lane is not None]
        def points(ops,t):
            return {op.point(*lane,t) for op in ops for lane in active}
        prev = set()
        for count,ops in phases:
            if not ops:
                prev = set()
                continue
            yield prev | points(ops,0)
            for t,_ in _runs(1,count,_period(ops,"t",q)):
                yield points(ops,t-1) | points(ops,t)
            # A boundary uses the real final iteration, not the final representative.
            prev = points(ops,count-1)


class Groups:
    """One target projection. Counts for V and the explanation share profiles."""
    def __init__(self, launch, matrix):
        self.matrix = matrix
        self.warps = warp_groups(launch,matrix)
        self.sectors = RequestProfile(matrix)
        self.lines = RequestProfile(matrix,128)
        for op,n in self.warps.items():
            self.sectors.add(op,n)
            self.lines.add(op,n)
        self.threads = _thread_profile(launch,matrix)
        # After a full line shift no two different rows can share a line.
        # Residues then suffice for every nonnegative explicit pitch as well.
        self.period = matrix.words_per_unit(128)
        self.peaks = [0]*(2*self.period)
        for points in _read_windows(launch,matrix):
            window = RequestProfile(matrix,128)
            window.add_group("ld",points)
            for p in range(len(self.peaks)):
                self.peaks[p] = max(self.peaks[p],128*window.requests(p).ld)

    def peak(self,pad):
        q = self.period
        return self.peaks[pad if pad<q else q+pad%q]

    def geometry(self,pad,capacity):
        return Geometry(self.sectors.requests(pad), self.threads.requests(pad),
                        self.lines.requests(pad), max(0,self.peak(pad)-capacity))


def footprint(launch,matrix,pad,kind=None):
    """Count physical-pitch address intervals touched, never synthetic warp IDs.

    The image of each projection is a rectangle, or a diagonal when both
    indices use the same variable. Merge sorted intervals across row edges.
    """
    x0,x1,y0,y1 = launch.domain
    intervals = set()
    for phase in launch.phases:
        for op in phase.ops:
            if op.matrix!=matrix or (kind is not None and op.kind!=kind):
                continue
            r,c = op.point(x0,y0,0)
            R,C = op.point(x1-1,y1-1,phase.count-1)
            for i in range(r,R+1):
                lo,hi = (c+i-r,)*2 if op.row==op.col else (c,C)
                intervals.add((i,lo,hi))
    width = matrix.width+pad
    base = matrix.base//matrix.element_bytes
    result = {}
    rows = sorted(intervals)
    for unit in (32,128,4096):
        q = matrix.words_per_unit(unit)
        last,total = -1,0
        for row,left,right in rows:
            origin = base+row*width
            first,end = (origin+left)//q,(origin+right)//q
            total += max(0,end-max(first,last+1)+1)
            last = max(last,end)
        result[unit] = total
    return result
