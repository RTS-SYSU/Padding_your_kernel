"""Warp-local repeat services, using only issue and first-use constraints.

One occurrence is a coalesced LD sector, never a lane. Sort issue indices
and deadlines separately for each sector. They bound its service *ranks*
even if loads return out of order. A common path is not a lockstep CTA.
"""
from collections import Counter, defaultdict
from dataclasses import dataclass
from heapq import heappop, heappush
from math import inf


@dataclass(slots=True)
class Span:
    """Consecutive steps with identical sector sets for each instruction.

    Flags 1 and 2 identify the endpoints of shrinking and expanding windows.
    Prefix/suffix flags refer to the external edge of a compressed run.
    """
    count: int
    stride: int
    first: int = 0
    inside: int = 0
    last: int = 0

    def flags(self, i):
        return (self.inside | (self.first if i == 0 else 0)
                | (self.last if i == self.count-1 else 0))

    def marked(self, bit):
        if self.inside & bit:
            return self.count
        if self.count == 1:
            return int(bool((self.first | self.last) & bit))
        return int(bool(self.first & bit)) + int(bool(self.last & bit))


def _unprotected(weights, ways):
    """Keep the heaviest line tags, irrespective of the line size."""
    slots, out = ways, 0
    for size in sorted(weights, reverse=True):
        keep = min(slots, weights[size])
        out += (weights[size] - keep)*size
        slots -= keep
    return out


def interval_cover(intervals, ways):
    """Lower bound for a warp and one local set. Intervals are inclusive.

    At every cut the ways most heavily used tags could protect the most
    sectors. At least the rest must be charged to distinct repeat endpoints.
    A selected interval may pay at many cuts but is selected only once.
    Greedy latest expiry solves these relaxed integer constraints exactly.
    It does not construct a cache execution or identify the missing loads.
    """
    if len(intervals) <= ways:
        return 0
    events = defaultdict(list)
    for start, end, line in intervals:
        events[start].append((line, end))
        events[end+1].append((line, None))
    active = Counter()
    weights = Counter()
    available, charged = [], []
    result = 0
    for t in sorted(events):
        # Remove expirations before insertions. The next reuse of the same
        # sector can start exactly one step after the previous interval ends.
        for line, end in events[t]:
            if end is None:
                n = active[line]
                weights[n] -= 1
                active[line] = n-1
                if n > 1:
                    weights[n-1] += 1
        for line, end in events[t]:
            if end is not None:
                n = active[line]
                if n:
                    weights[n] -= 1
                weights[n+1] += 1
                active[line] = n+1
                heappush(available, -end)
        while charged and charged[0] < t:
            heappop(charged)
        need = _unprotected(weights, ways)
        while len(charged) < need:
            # Expired unselected intervals cannot win this maximum.
            end = -heappop(available)
            if end < t:
                raise ValueError("interval demand exceeds active endpoints")
            heappush(charged, end)
            result += 1
    return result


class _Tags:
    """Distinct labels with largest timestamps per set, up to a threshold.

    A query asks how many labels exceed a timestamp. A discarded label can
    never change the truncated count, unless a later event reinserts it.
    """
    def __init__(self, mapping, limit):
        self.mapping = mapping
        self.limit = limit
        self.sets = defaultdict(dict)
        self.windows = defaultdict(list)

    def add(self, line, value):
        code = self.mapping._code(line)
        best = self.sets[code]
        if value <= best.get(line, -1):
            return
        best[line] = value
        if len(best) > self.limit:
            del best[min(best, key=best.get)]
        # For each rank keep a bound over all groups within this window.
        # An unknown permutation can match only one of them to a given set.
        peaks = self.windows[code//self.mapping.groups]
        for j, v in enumerate(sorted(best.values(), reverse=True)):
            if j == len(peaks):
                peaks.append(v)
            elif v > peaks[j]:
                peaks[j] = v

    def possible(self, line, issue):
        code = self.mapping._code(line)
        n = sum(v > issue for v in self.sets[code].values())
        if len(self.windows) > 1:
            window = code//self.mapping.groups
            n += sum(v > issue for w, peaks in self.windows.items()
                     if w != window for v in peaks)
        return n

    def required(self, line, deadline):
        # Include the reused line once, even if another of its sectors
        # refreshes it. Other windows need not match this group.
        best = self.sets[self.mapping._code(line)]
        return 1 + sum(v >= deadline for tag,v in best.items() if tag != line)


def _pressures(visits, queries, mapping, thresholds):
    """Count repeat ranks reaching each same-set distinct-label threshold.

    visits: (issue, deadline, set of lines)
    queries: (I_j, D_j, I_{j+1}, D_{j+1}, line), separately sorted ranks.
    All bounds consider only this warp's reads of this target allocation.
    """
    lower, upper = [0]*len(thresholds), [0]*len(thresholds)
    if not queries:
        return lower, upper
    possible = _Tags(mapping, max(thresholds))
    pending = iter(visits)  # already sorted by issue
    event = next(pending, None)
    for i, _, _, d_next, line in sorted(queries, key=lambda q:q[3]):
        while event and event[0] < d_next:
            for other in event[2]:
                possible.add(other, event[1])
            event = next(pending, None)
        n = possible.possible(line, i)
        for j, limit in enumerate(thresholds):
            upper[j] += n >= limit

    required = _Tags(mapping, max(thresholds))
    pending = iter(sorted(visits, key=lambda v:v[1]))
    event = next(pending, None)
    for _, d, i_next, _, line in sorted(queries, key=lambda q:q[2]):
        if d > i_next:
            continue
        while event and event[1] <= i_next:
            for other in event[2]:
                required.add(other, event[0])
            event = next(pending, None)
        n = required.required(line, d)
        for j, limit in enumerate(thresholds):
            lower[j] += n >= limit
    return lower, upper


def _few_stripes(sectors, mapping, thresholds):
    """One aligned group-count stripe hits each group at most once.

    Within such a stripe the high bits are constant, so the low bits
    undergo a single permutation. A calibration window may change this
    permutation, but cannot invalidate the bound when stripes align.
    """
    if mapping.window_bytes and mapping.window_bytes % (mapping.line_bytes*mapping.groups):
        return False
    width = mapping.sectors_per_line*mapping.groups
    return max(sectors)//width - min(sectors)//width + 1 < min(thresholds)


def _scope_upper(weights, mapping, thresholds):
    """Charge each repeat once; zero-weight lines still compete for a group."""
    sizes = Counter(mapping._code(line) for line in weights)
    peaks = Counter()
    for group,n in sizes.items():
        w = group//mapping.groups
        peaks[w] = max(peaks[w],n)
    total = sum(peaks.values())
    out = [0]*len(thresholds)
    for line,count in weights.items():
        if count:
            group = mapping._code(line)
            n = sizes[group] + total - peaks[group//mapping.groups]
            for j,q in enumerate(thresholds):
                if n >= q:
                    out[j] += count
    return out


def block_positions(records, side, mapping, thresholds):
    """One CTA, arbitrary progress. Count both warp and CTA repeat endpoints.

    For a sector read m times by w warps, there are m-w warp repeats
    and w-1 further CTA repeats. The first warp's identity is irrelevant
    because every occurrence of that sector has the same group.
    """
    union = set()
    sectors_per_line = mapping.sectors_per_line if mapping else None
    weights = Counter()
    shared = Counter()
    for events in records.values():
        seen = set()
        for span,_,pair in events:
            if mapping:
                for z in pair[side]:
                    # Include even lines with zero repeats as competitors.
                    weights[z//sectors_per_line] += span.count - (z not in seen)
            seen.update(pair[side])
        if mapping:
            for z in seen & union:
                shared[z//sectors_per_line] += 1
        union.update(seen)
    if not mapping:
        return len(union), None, None
    warp = (_scope_upper(weights, mapping, thresholds) if any(weights.values())
            else [0]*len(thresholds))
    cta = warp
    if shared:
        weights.update(shared)
        cta = _scope_upper(weights, mapping, thresholds)
    return len(union), warp, cta


def _unordered(records, side, mapping, thresholds):
    """Unknown instruction order. Every member may be the first service."""
    bit = 1 << side
    counts = Counter()
    unmarked = set()
    covered = 0
    for span, _, pair in records:
        sectors = pair[side]
        marked = span.marked(bit)
        covered += marked * len(sectors)
        if marked != span.count:
            unmarked.update(sectors)
        for z in sectors:
            counts[z] += span.count
    first = len(counts)
    repeat = sum(counts.values()) - first
    # A class entirely inside the marked set must spend one occurrence
    # on its first service, even if no service order is known.
    covered -= first - len(unmarked)
    upper = [0]*len(thresholds)
    if mapping and repeat and not _few_stripes(counts, mapping, thresholds):
        sectors_per_line = mapping.sectors_per_line
        weights = Counter()
        for z, frequency in counts.items():
            weights[z//sectors_per_line] += frequency-1
        upper = _scope_upper(weights, mapping, thresholds)
    return first, repeat, covered, 0, 0, [0]*len(thresholds), upper


def _timeline(records, order, side, mapping, thresholds):
    """Expand a single warp. No issue-to-service identity is assumed."""
    bit = 1 << side
    sectors_per_line = mapping.sectors_per_line if mapping else 128 // 32
    visits = []
    classes = defaultdict(list)
    for span, ordinal, pair in records:
        sectors = pair[side]
        lines = {z//sectors_per_line for z in sectors}
        for k in range(span.count):
            issue, need = order[ordinal+k*span.stride]
            deadline = inf if need is None else need
            mark = bool(span.flags(k) & bit)
            visits.append((issue, deadline, lines))
            for z in sectors:
                classes[z].append((issue, deadline, mark))
    repeat = covered = certified = 0
    queries = []
    groups = defaultdict(list)
    for z, members in classes.items():
        if len(members) <= 1:
            continue
        line = z//sectors_per_line
        repeat += len(members)-1
        members.sort()
        deadlines = sorted(d for _,d,_ in members)
        # The earliest service must issue before the first deadline.
        marked = sum(m for _,_,m in members)
        if marked:
            covered += marked - int(all(m for i,_,m in members if i < deadlines[0]))
        for j in range(len(members)-1):
            issue, after = members[j][0], members[j+1][0]
            deadline = deadlines[j]
            if deadline <= after:
                certified += 1
                if mapping:
                    groups[mapping._code(line)].append((deadline, after, line))
            if mapping:
                queries.append((issue, deadline, after, deadlines[j+1], line))
    cut = sum(interval_cover(spans, mapping.ways) for spans in groups.values())
    visits.sort(key=lambda v:v[0])
    lower, upper = _pressures(visits, queries, mapping, thresholds)
    return len(classes), repeat, covered, certified, cut, lower, upper


def _serial_runs(records, side, mapping, thresholds):
    """Factor schedule-certified runs, without testing any specific index form.

    The caller established serial target reads. Consecutive identical
    reads may form one batch. If each sector belongs to just one batch,
    its repeat gaps are all between identical successive sector sets.
    """
    bit = 1 << side
    seen, batches = set(), []
    repeat = covered = 0
    previous = None
    for span, _, pair in records:
        sectors = pair[side]
        new = len(sectors-seen)
        repeat += span.count*len(sectors) - new
        # All first touches within this span occur in its first step, even
        # when that step has multiple reads or overlapping sector sets.
        covered += span.marked(bit)*len(sectors) - new*bool(span.flags(0) & bit)
        if batches is not None:
            if batches and batches[-1][0] == sectors:
                batches[-1][1] += span.count
            elif new != len(sectors) or (span is previous and span.count > 1):
                batches = None
            else:
                batches.append([sectors,span.count])
        seen.update(sectors)
        previous = span
    upper = [0]*len(thresholds)
    if not mapping or not repeat or _few_stripes(seen, mapping, thresholds):
        return len(seen),repeat,covered,repeat,0,upper.copy(),upper
    if batches is None:
        return None
    cut = 0
    sectors_per_line = mapping.sectors_per_line
    for sectors,count in batches:
        copies = count-1
        if not copies:
            continue
        weights = Counter(z//sectors_per_line for z in sectors)
        sizes = Counter()
        loads = Counter()
        for line, weight in weights.items():
            group = mapping._code(line)
            sizes[group] += 1
            loads[group] += weight
        if max(sizes.values()) > mapping.ways:
            by_group = defaultdict(list)
            for line, weight in weights.items():
                group = mapping._code(line)
                if sizes[group] > mapping.ways:
                    by_group[group].append(weight)
            cut += copies * sum(sum(sorted(items, reverse=True)[mapping.ways:])
                                for items in by_group.values())
        windows = {g//mapping.groups for g in sizes}
        if len(windows) == 1:
            for j, q in enumerate(thresholds):
                upper[j] += copies * sum(loads[g] for g,n in sizes.items() if n >= q)
        elif len(windows) == 2 and len(weights) == len(sectors):
            # If a merged group reaches q, one side has >= ceil(q/2)
            # labels. A smaller counterpart contributes at most ceil(q/2)-1.
            for j,q in enumerate(thresholds):
                half = (q+1)//2
                bound = sum(n+half-1 for n in sizes.values() if n >= half)
                upper[j] += copies * min(len(sectors), bound)
        else:
            for j in range(len(upper)):
                upper[j] += copies * len(sectors)
    return len(seen), repeat, covered, repeat, cut, [0]*len(thresholds), upper


def common_repeats(records, order, serial):
    """Actual same-lane requests that must be repeats in both layouts.

    If orders overlap, a read issuing at or after any earlier deadline for
    this sector cannot be its first service. No other ranks are identified.
    """
    if order is None:
        return 0
    count = 0
    if serial:
        old,new = set(),set()
        for span,_,(a,b,matched) in records:
            count += sum(x in old and y in new for x,y in matched)
            count += (span.count-1)*len(matched)
            old.update(a)
            new.update(b)
        return count
    first = ({},{})
    for span,ordinal,pair in records:
        deadline = min(order[ordinal+j*span.stride][1] or inf for j in range(span.count))
        for side in (0,1):
            for z in pair[side]:
                first[side][z] = min(first[side].get(z,inf), deadline)
    for span,ordinal,(_,_,matched) in records:
        for j in range(span.count):
            i = order[ordinal+j*span.stride][0]
            count += sum(first[0][a] <= i and first[1][b] <= i for a,b in matched)
    return count


def warp_reuse(records, order, side, mapping, thresholds, *, serial=False):
    """Return first, repeat, window capacity, certified, cut, lower and upper."""
    if len(records) == 1 and records[0][0].count == 1:
        return len(records[0][2][side]), 0, 0, 0, 0, [0]*len(thresholds), [0]*len(thresholds)
    if order is None:
        return _unordered(records, side, mapping, thresholds)
    if serial:
        result = _serial_runs(records, side, mapping, thresholds)
        if result is not None:
            return result
    return _timeline(records, order, side, mapping, thresholds)
