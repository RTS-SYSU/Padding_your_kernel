"""Exact capacity sweep and partial-information analysis for the frozen selector.

Inputs contain no performance data. Costs are minimised. The first vector
has any positive dimension; pads are 0..len(a)-1. See the accompanying proof.
"""
from collections import defaultdict
from heapq import heappop, heappush
from math import inf


def le(a, b):
    return all(x <= y for x, y in zip(a, b, strict=True))


def select(a, z, d):
    """Literal protected Pareto selector over ALL pads, independent of the sweep."""
    v = [(*key, x) for key, x in zip(a, z, strict=True)]
    allowed = [i for i, key in enumerate(v) if le(key, v[0])]
    k = next(i for i in allowed if not any(v[h] != v[i] and le(v[h], v[i]) for h in allowed))
    ties = tuple(i for i in allowed if v[i] == v[k])
    return min(ties, key=lambda i: (d[i], i)), k, ties


def active_spans(a, q):
    """For every pad return its single viable interval [lo,hi), or None."""
    minima = {}
    for key, x in zip(a, q, strict=True):
        minima[key] = min(minima.get(key, inf), x)
    better = {k: min((u for h, u in minima.items() if h != k and le(h, k)), default=inf)
              for k in minima if le(k, a[0])}
    out = []
    for key, x in zip(a, q):
        y, hi = minima[key], better.get(key, 0)
        lo = max(y if y > q[0] else 0, x if x > y else 0)
        out.append((lo, hi) if y < hi and lo < hi else None)
    return out


def sweep(a, q, d):
    """Maximal contiguous *selection* intervals, without visiting every C."""
    spans = active_spans(a, q)
    starts = defaultdict(list)
    ends = defaultdict(list)
    for i, span in enumerate(spans):
        if span:
            lo, hi = span
            starts[lo].append(i)
            ends[hi].append(i)
    events = sorted({0, inf, *starts, *ends})
    on = set()
    first, by_key, regions = [], defaultdict(list), []
    for lo, hi in zip(events, events[1:]):
        for i in ends[lo]:
            on.remove(i)
        for i in starts[lo]:
            on.add(i)
            heappush(first, i)
            heappush(by_key[a[i]], (d[i], i))
        while first and first[0] not in on:
            heappop(first)
        assert first
        choices = by_key[a[first[0]]]
        while choices[0][1] not in on:
            heappop(choices)
        winner = choices[0][1]
        if regions and regions[-1][2] == winner:
            regions[-1] = (regions[-1][0], hi, winner)
        else:
            regions.append((lo, hi, winner))
    return regions


def uniform_phase(width, rows, base_words, words, r):
    """Sufficient for equality of the first and later Q in a pitch phase.

    No two adjacent logical rows may share an interval, even at the original
    pitch. All labels are then preserved up to renaming on adding a whole line.
    """
    return all((base_words + i*(width+r) + width-1)//words <
               (base_words + (i+1)*(width+r))//words for i in range(min(rows-1, words)))


def possible(a, lower, upper, d, period=None, equal=()):
    """Exact output set and witnesses over the stated integer envelope.

    An unstructured box uses period=n. Otherwise the first period has costs
    x_r, every later member of r has common cost y_r >= x_r. For r in equal,
    y_r=x_r. a is componentwise nondecreasing on the same chains and constant
    after the first shift. Actual Q's may have additional correlations.
    """
    n = len(a)
    if not (n and n == len(lower) == len(upper) == len(d)):
        raise ValueError("arrays must have one entry per pad")
    if not all(isinstance(l, int) and isinstance(u, int) and 0 <= l <= u
               for l, u in zip(lower, upper)):
        raise ValueError("invalid integer bounds")
    if period is None:
        period = n
    if period < 1:
        raise ValueError("positive phase period required")
    t = min(period, n)
    equal = set(equal)
    tails = [list(range(i+t, n, t)) for i in range(t)]
    lo, hi = list(lower[:t]), list(upper[:t])
    ly, uy = list(lo), list(hi)
    rank = [(score, j) for j, score in enumerate(d)]
    best = list(rank[:t])
    for i, tail in enumerate(tails):
        if tail:
            if not all(a[j] == a[tail[0]] and le(a[i], a[j]) for j in tail):
                raise ValueError("inconsistent chain geometry")
            ly[i] = max(lower[j] for j in tail)
            uy[i] = min(upper[j] for j in tail)
            hi[i] = min(hi[i], uy[i])
            if i in equal:
                lo[i] = max(lo[i], ly[i])
                if a[i] == a[tail[0]]:
                    best[i] = min(best[i], *(rank[j] for j in tail))
            if ly[i] > uy[i] or lo[i] > hi[i]:
                raise ValueError("empty phase envelope")

    ok = [i for i in range(t) if le(a[i], a[0])]
    sets = {key: [i for i in ok if a[i] == key] for key in {a[i] for i in ok}}
    smaller = {key: [i for i in ok if a[i] != key and le(a[i], key)] for key in sets}
    out = {}
    for j in range(n):
        r = j % t
        key = a[j]
        if key not in sets or a[r] != key:
            continue
        if j >= t and rank[j] != min(rank[h] for h in tails[r]):
            continue
        # k is the first active geometry representative. The leader of j
        # must tie it. A tail alone cannot improve upon its own leader.
        for k in sets[key]:
            if k > r:
                break
            m = max(lo[k], lo[r], ly[r] if j >= t else 0)
            if m > min(hi[k], hi[r]):
                continue
            x = lo[:]
            for i in smaller[key]:
                x[i] = max(x[i], m+1)
            for i in sets[key]:
                x[i] = max(x[i], m + int(i < k or best[i] < rank[j]))
            if x[k] != m or x[r] != m or any(x[i] > hi[i] for i in ok):
                continue
            if k:
                # 0 must be dominated by a leader in the suffix. Make its
                # excess as small as that allows, so protection is strictest.
                b = min((x[i] + int(a[i] == a[0]) for i in ok if i >= k), default=inf)
                x[0] = max(x[0], m, b)
                if x[0] > hi[0]:
                    continue
                x[1:k] = hi[1:k]
            y = [x[i] if i in equal else uy[i] for i in range(t)]
            if j >= t:
                y[r] = m
            # Impossible late tie-breaks or surviving prefix points are
            # detected by a final literal selector, also yielding a witness.
            z = x + [y[i % t] for i in range(t, n)]
            if any(not (l <= val <= u) for l, val, u in zip(lower, z, upper)):
                continue
            if select(a, z, d)[:2] == (j, k):
                out[j] = z
                break
    if not out:
        raise AssertionError("a nonempty envelope must have at least one output")
    return out
