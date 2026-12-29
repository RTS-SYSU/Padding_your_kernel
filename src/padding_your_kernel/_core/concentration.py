"""Geometric tie-break for the uniform selector, independent of measurements.

These are virtual address buckets, not inferred cache sets or service queues.
"""
from collections import Counter

from .parametric import DEFAULT_UNITS, _integer

LINE = DEFAULT_UNITS.line_bytes


def _validate(bucket, window, line_bytes):
    if not (_integer(line_bytes, 1) and _integer(bucket, line_bytes) and _integer(window, bucket) and
            bucket % line_bytes == window % bucket == 0):
        raise ValueError("expected whole lines per bucket and buckets per window")


def excess(lines, *, bucket, window, line_bytes=LINE):
    """Worst excess occupancy over all contiguous runs of distinct line IDs.

    Within each constant ceil(length / k) band, extending a run cannot
    reduce its largest bucket count. Only the longest length is needed.
    """
    _validate(bucket, window, line_bytes)
    k = window//bucket
    bins = [(line*line_bytes//bucket) % k for line in sorted(set(lines))]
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
