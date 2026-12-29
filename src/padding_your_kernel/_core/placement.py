"""Exact worst tag deficits for all common homogeneous capacities.

Labels within an aligned band are either addressed directly (modulo),
or permuted by a common unknown permutation. For the latter, each layout
takes its own worst case, including all whole-line phases.
"""

from collections import Counter, defaultdict


def reduce_spans(spans, k):
    """Reduce a sorted union without changing either placement profile.

    A run of >= k consecutive labels separates its left and right ends in
    every shifted k-band partition. Keep at least k and count any removed
    periods as fully occupied bands (one label per fixed set). Likewise a
    gap with endpoint distance >= k can shrink by multiples of k as long as
    it still separates the two runs. These operations never merge end
    fragments, even when the band phase changes.
    """
    periods = 0
    residual = []
    end = None
    for lo, hi in spans:
        distance = 0 if end is None else lo - end
        if distance >= k:
            distance = k + distance % k
        left = 0 if end is None else residual[-1][1] + distance
        n = hi - lo + 1
        extra = max(0, n // k - 1)
        periods += extra
        residual.append((left, left + n - 1 - extra * k))
        end = hi
    # Reflection permutes set and slice names, and reverses band phases.
    right = residual[-1][1]
    mirror = tuple((right - b, right - a) for a, b in reversed(residual))
    return periods, min(tuple(residual), mirror)


def band_profiles(lines, k, full):
    """Occupancy histograms at all band phases, including stripped bands.

    For a given phase at most one label leaves each band. When two
    consecutive bands both send a label, the second band simultaneously
    receives one. Only the endpoints of each sending run change size.
    The sum of min(occupation,j) depends on the histogram, not on band IDs.
    """
    sizes = Counter()
    events = defaultdict(set)
    for z in lines:
        group, low = divmod(z, k)
        sizes[group] += 1
        if low:
            events[k - low].add(group)
    hist = Counter(sizes.values())
    if full:
        hist[k] += full

    def adjust(g, delta):
        n = sizes[g]
        if n:
            hist[n] -= 1
            if not hist[n]:
                del hist[n]
        sizes[g] += delta
        if n + delta:
            hist[n + delta] += 1

    yield tuple(sorted(hist.items()))
    for t in sorted(events):
        moves = events[t]
        for g in moves:
            if g - 1 not in moves:
                adjust(g, -1)
            if g + 1 not in moves:
                adjust(g + 1, 1)
        yield tuple(sorted(hist.items()))


def top(lines, k):
    """B(t) is constant once t reaches N, independently of the group count."""
    n = max(full * k + len(part) for full, part in lines)
    m = min(n, k)
    if all(not full and max(x) - min(x) < k for full, x in lines):
        return [min(n, 2 * j) for j in range(m + 1)]
    profiles = set()
    for full, u in lines:
        profiles.update(band_profiles(u, k, full))
    result = [0] * (m + 1)
    for profile in profiles:
        remaining = sum(c for _, c in profile)
        prefix = 0
        j = 0
        for size, count in profile:
            while j < size:
                j += 1
                prefix += remaining
                result[j] = max(result[j], prefix)
            remaining -= count
        for idx in range(j + 1, m + 1):
            if result[idx] >= prefix:
                break
            result[idx] = prefix
    if result[-1] != n:
        raise ArithmeticError("missing occupancy profile")
    return result


def low(lines, k, f):
    """Nonempty slices only. Actual slice numbers are immaterial to homogeneous budgets."""
    layouts = set()
    for full, labels in lines:
        by_slice = defaultdict(list)
        counts = Counter(z % k for z in labels)
        for g in range(k) if full else counts:
            by_slice[g % f].append(full + counts[g])
        layouts.add(
            tuple(sorted(tuple(sorted(counts)) for counts in by_slice.values()))
        )
    return layouts


def fixed(layouts, a):
    """For this a, the full piecewise-linear curve at integer capacities d."""
    options = set()
    for x in layouts:
        n = sum(map(sum, x))
        per = tuple(sorted(sum(min(a, t) for t in counts) for counts in x))
        options.add((n, per))
    size = max(max(x) for _, x in options)
    out = [0] * (1 + size)
    for n, weights in options:
        active = len(weights)
        hist = Counter(weights)
        out[0] = max(out[0], n)
        for d in range(1, size + 1):
            n -= active
            out[d] = max(out[d], n)
            active -= hist[d]
    return out


def free(prefix, q, a):
    """All relevant cuts. Saturate the final prefix at the next full slice."""
    last = len(prefix) - 1
    k = (last + q - 1) // q
    # Evaluate the last incomplete slice using its actual partial prefix and
    # the next whole-slice breakpoint. No loop through a very large q.
    constants = [
        max(prefix[j] - (j % q) * a for j in range(i * q, min(last + 1, (i + 1) * q)))
        for i in range(k)
    ]
    constants.append(prefix[-1])
    return [
        max(z - i * d for i, z in enumerate(constants))
        for d in range(min(a * q, prefix[-1]) + 1)
    ]


class Pressure:
    """Saturate both integer budgets at the largest demand that can use them."""

    @classmethod
    def from_spans(cls, spans, hardware):
        reduced = {reduce_spans(row, hardware.groups) for row in spans}
        blocks = [
            (full, tuple(z for x, y in row for z in range(x, y + 1)))
            for full, row in reduced
        ]
        return cls(blocks, hardware, reduced=True)

    def __init__(self, blocks, hardware, *, line_bytes=None, reduced=False):
        if not reduced:
            blocks = [(0, b) for b in blocks]
        k, f = hardware.groups, hardware.slices
        self.q = k // f
        self.ways = hardware.ways
        self.layouts = low(blocks, k, f)
        self.prefix = top(blocks, k)
        self.total = self.prefix[-1]
        mod_peak = max(max(max(t) for t in layout) for layout in self.layouts)
        self.max_group = max(mod_peak, self.prefix[1])
        self.facts = dict(
            peak_lines=self.total,
            group_mod=mod_peak,
            slice_mod=max(max(sum(t) for t in layout) for layout in self.layouts),
            group_permutation=self.prefix[1],
            slice_permutation=self.prefix[min(self.q, len(self.prefix) - 1)],
        )
        self._curves = {}

    def curve(self, model, a):
        if not a:
            return [self.total]
        i = min(a, self.max_group)
        if (model, i) not in self._curves:
            self._curves[model, i] = (
                fixed(self.layouts, i)
                if model == "mod"
                else free(self.prefix, self.q, i)
            )
        return self._curves[model, i]


def compare_budget(before, after, model):
    """Compare both envelopes for every (a,d), retaining an extremal witness.

    Beyond the highest attainable group count both profiles are constant in
    a. Once d reaches the highest admissible slice occupancy, additional
    values of d also have identical effects. Count these copies exactly.
    """
    cap = min(before.ways, max(before.max_group, after.max_group))
    best = None
    decreases = increases = checked = 0
    for a in range(cap + 1):
        left, right = before.curve(model, a), after.curve(model, a)
        cut = max(len(left), len(right)) - 1
        for d in range(cut + 1):
            b, y = left[min(d, len(left) - 1)], right[min(d, len(right) - 1)]
            delta = y - b
            if best is None or delta > best["max_delta"]:
                best = dict(max_delta=delta, ways=a, slice_lines=d, before=b, after=y)
            copies = before.ways - a + 1 if a == cap else 1
            if d == cut:
                count = (
                    copies * (a * before.q - d + 1)
                    + before.q * copies * (copies - 1) // 2
                )
            else:
                count = copies
            decreases += count * (delta < 0)
            increases += count * (delta > 0)
            checked += count
    expected = (before.ways + 1) + before.q * before.ways * (before.ways + 1) // 2
    if checked != expected:
        raise ArithmeticError("capacity intervals do not cover the structural budgets")
    return dict(**best, budgets=checked, increases=increases, decreases=decreases)


def placement(before, after):
    return dict(
        base=before.facts,
        candidate=after.facts,
        mod=compare_budget(before, after, "mod"),
        permutation=compare_budget(before, after, "permutation"),
    )
