"""Select a row padding for one allocation from its access counts."""
from collections import defaultdict
from dataclasses import dataclass

from .parametric import Matrix, RequestProfile, Requests, _integer


@dataclass(frozen=True)
class Geometry:
    warp_sectors: Requests
    thread_sectors: Requests
    warp_lines: Requests
    excess_bytes: int

    def costs(self):
        metrics = {}
        for name in ("warp_sectors", "thread_sectors", "warp_lines"):
            pair = getattr(self, name)
            metrics[name+"_ld"] = pair.ld
            metrics[name+"_st"] = pair.st
        metrics["excess_bytes"] = self.excess_bytes
        if not all(_integer(v) for v in metrics.values()):
            raise ValueError("expected nonnegative geometric counts")
        return metrics


def _le(a, b):
    return all(a[k] <= b[k] for k in a)


def _frontier(costs):
    # Each distinct undominated vector keeps its least-padding representative.
    result = []
    for p, v in costs.items():
        if any(_le(costs[i], v) for i in result):
            continue
        result = [i for i in result if not _le(v, costs[i])]
        result.append(p)
    return result


def select_geometry(matrix: Matrix, geometry, *, max_pad, capacity_bytes):
    """geometry(p, capacity_bytes) must use the fixed groups defined by Reference.

    Compressed analytical evaluators may replace enumeration of the coordinates.
    Adding one line's worth of elements can only split groups at both scales.
    """
    if not _integer(max_pad) or not _integer(capacity_bytes):
        raise ValueError("nonnegative integer budget and capacity required")
    period = matrix.words_per_unit(128)
    limit = min(max_pad+1, period)
    costs = {p: geometry(p, capacity_bytes).costs() for p in range(limit)}
    if not any(costs[0][k] for k in ("warp_sectors_ld", "warp_sectors_st")):
        raise ValueError("no active access to the target allocation")
    base = costs[0]
    minimum = {k: min(v[k] for v in costs.values()) for k in base}
    relevant = [k for k in base if any(v[k] != base[k] for v in costs.values())]
    frontier = _frontier(costs)
    safe = [p for p in frontier if _le(costs[p], base)]
    winner = min(safe)  # zero or a point that dominates zero always survives
    # A tie at a later pitch must also tie at its least representative
    # (otherwise that representative would dominate the winner). Beyond
    # the first shift, rows cannot share a unit and all counts repeat.
    ties = [p for p,v in costs.items() if v == costs[winner]]
    equivalent = []
    for p in ties:
        end = p+period*((max_pad-p)//period)
        if end > p and geometry(p+period, capacity_bytes).costs() != costs[p]:
            end = p
        equivalent.append(dict(first=p, last=end, step=period))
    return dict(pad=winner, max_pad=max_pad, capacity_bytes=capacity_bytes,
                representatives=limit, varying_on_representatives=relevant,
                baseline=base, selected=costs[winner], lower_envelope=minimum,
                common_minimum=costs[winner] == minimum,
                improved=[k for k in base if costs[winner][k] < base[k]],
                frontier=[dict(pad=p, costs=costs[p], no_worse_than_zero=p in safe) for p in frontier],
                equivalent_pads=equivalent)


class Reference:
    """Direct fixed-mapping implementation, meant for small problems and audits.

    One add_cta per block. Each step is an iterable of (warp_index, WarpOp),
    with the original lane slots including inactive lanes. Supply empty steps
    explicitly. Repetitions must preserve all three groupings at every pad.
    """
    def __init__(self, matrix: Matrix):
        self.matrix = matrix
        self._sectors = RequestProfile(matrix)
        self._thread = RequestProfile(matrix)
        self._lines = RequestProfile(matrix, 128)
        self._peaks = [0]*(2*matrix.words_per_unit(128))

    def add_cta(self, steps, copies=1):
        if not _integer(copies, 1):
            raise ValueError("invalid CTA multiplicity")
        threads = defaultdict(set)
        previous = set()
        for step in steps:
            current = set()
            for warp, op in step:
                if not _integer(warp) or warp >= 32 or op.matrix != self.matrix:
                    raise ValueError("invalid warp or mixed allocations")
                self._sectors.add(op, copies)
                self._lines.add(op, copies)
                for lane, point in enumerate(op.coords):
                    if point is None:
                        continue
                    threads[warp, lane, op.kind].add(point)
                    if op.kind == "ld":
                        current.add(point)
            window = RequestProfile(self.matrix, 128)
            window.add_group("ld", previous | current)
            for p, value in enumerate(self._peaks):
                self._peaks[p] = max(value, 128*window.requests(p).ld)
            previous = current
        for (_, _, kind), points in threads.items():
            self._thread.add_group(kind, points, copies)

    def _geometry(self, pad, capacity_bytes):
        return Geometry(self._sectors.requests(pad), self._thread.requests(pad),
                        self._lines.requests(pad), max(0, self._peaks[pad]-capacity_bytes))

    def select(self, *, max_pad, capacity_bytes):
        return select_geometry(self.matrix, self._geometry, max_pad=max_pad, capacity_bytes=capacity_bytes)
