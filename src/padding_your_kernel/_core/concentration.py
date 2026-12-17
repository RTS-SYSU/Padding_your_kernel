"""Geometric tie-break for the uniform selector, independent of measurements.

These are virtual address buckets, not inferred cache sets or service queues.
"""
from collections import Counter

from .parametric import _integer
from .unified import Reference

LINE = 128


def _validate(bucket, window):
    if not (_integer(bucket, LINE) and _integer(window, bucket) and
            bucket % LINE == window % bucket == 0):
        raise ValueError("expected whole 128-byte lines per bucket and buckets per window")


def excess(lines, *, bucket=256, window=4096):
    """Worst excess occupancy over all contiguous runs of distinct line IDs.

    Within each constant ceil(length / k) band, extending a run cannot
    reduce its largest bucket count. Only the longest length is needed.
    """
    _validate(bucket, window)
    k = window//bucket
    bins = [(line*LINE//bucket) % k for line in sorted(set(lines))]
    n, score = len(bins), 0
    for start in range(0, n, k):
        length = min(n, start+k)
        ideal = 1+start//k
        counts = Counter(bins[:length])
        score = max(score, max(counts.values())-ideal)
        for i in range(length, n):
            counts[bins[i-length]] -= 1
            counts[bins[i]] += 1
            score = max(score, counts[bins[i]]-ideal)
    return score


def refine(matrix, result, operations, *, bucket=256, window=4096):
    """Refine one previously verified V-equivalence class.

    operations supplies all target LD/ST instructions or representatives
    proven exact for the maximum, including masks and boundary instructions.
    No other vector, even on the Pareto frontier, can enter this comparison.
    """
    _validate(bucket, window)
    period = matrix.words_per_unit(window)
    phases = []
    for family in result["equivalent_pads"]:
        first, last, step = (family[k] for k in ("first", "last", "step"))
        if step != matrix.words_per_unit(LINE) or last > result["max_pad"] or first > last:
            raise ValueError("incompatible geometry class")
        # On a tied chain, no single warp instruction can split any old
        # interval on adding a whole line. Hence its ordered bucket sequence
        # repeats after one window, even for short rows.
        for p in range(first, min(first+period, last+1), step):
            phases.append(dict(first=p, last=p+period*((last-p)//period),
                               step=period, excess=0))
    active = False
    for op in operations:
        if op.matrix != matrix:
            raise ValueError("expected one target allocation")
        if not any(pos is not None for pos in op.coords):
            continue
        active = True
        for phase in phases:
            d = excess(op.touched(phase["first"], LINE), bucket=bucket, window=window)
            phase["excess"] = max(phase["excess"], d)
    if not active:
        raise ValueError("no active instructions")
    phases.sort(key=lambda v: v["first"])
    winner = min(phases, key=lambda v: (v["excess"], v["first"]))
    return dict(result, pad=winner["first"], geometry_pad=result["pad"],
                bucket_bytes=bucket, window_bytes=window,
                min_excess=winner["excess"], concentration=phases)


class BalancedReference(Reference):
    """Small, explicit CTA reference. Copies must preserve bucket excess too."""
    def __init__(self, matrix):
        super().__init__(matrix)
        self._ops = set()

    def add_cta(self, steps, copies=1):
        def remember():
            for step in steps:
                entries = list(step)
                self._ops.update(op for _, op in entries)
                yield entries
        super().add_cta(remember(), copies)

    def select(self, *, max_pad, capacity_bytes, bucket=256, window=4096):
        result = super().select(max_pad=max_pad, capacity_bytes=capacity_bytes)
        return refine(self.matrix, result, self._ops, bucket=bucket, window=window)
