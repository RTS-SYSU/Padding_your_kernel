"""Exact dependency and address-set algorithms, independent of any operator.

A read has a dynamic issue and a result-ready event. Only mandatory edges
belong in the DAG. Resources are distinct hashable labels such as line IDs.
"""
from bisect import bisect_left
from collections import Counter
from graphlib import TopologicalSorter
from heapq import heappop, heappush


def thresholds(issue, ready, handover=True):
    """Exclusive lifetime endpoints. A read can outlive a later read."""
    if len(issue) != len(ready) or any(a >= b for a,b in zip(issue, issue[1:])):
        raise ValueError("strictly ordered issue slots required")
    if any(d <= s for s,d in zip(issue, ready)):
        raise ValueError("read must issue before its mandatory return")
    if not handover:
        return list(ready)
    suffix = [float("inf")]*(len(issue)+1)
    for i in reversed(range(len(issue))):
        suffix[i] = min(ready[i], suffix[i+1])
    return [suffix[bisect_left(issue, d)] for d in ready]


def _scan(issue, ready, labels, handover):
    if len(issue) != len(labels):
        raise ValueError("one label set per issue required")
    stop = thresholds(issue, ready, handover)
    ends, active = [], Counter()
    for j, s in enumerate(issue):
        while ends and ends[0][0] <= s:
            _, idx = heappop(ends)
            for key in labels[idx]:
                active[key] -= 1
                if not active[key]:
                    del active[key]
        for label in labels[j]:
            active[label] += 1
        heappush(ends, (stop[j], j))
        yield active


def single(issue, ready, labels, handover=True):
    return max((len(a) for a in _scan(issue, ready, labels, handover)), default=0)


def options(issue, ready, labels, handover=True):
    return {frozenset(a) for a in _scan(issue, ready, labels, handover)} or {frozenset()}


def independent(choices):
    """Union maximum across independent warps, including shared lines.

    The state records only covered labels that may recur in a future warp.
    Every label no longer in scope is counted once and immediately forgotten.
    The cost can grow exponentially with the number of shared boundary labels.
    """
    remaining = Counter()
    for family in choices:
        if not family:
            raise ValueError("an idle warp must provide an empty-set option")
        remaining.update(frozenset().union(*family))
    states = {frozenset(): 0}
    for family in choices:
        here = frozenset().union(*family)
        for key in here:
            remaining[key] -= 1
            if not remaining[key]:
                del remaining[key]
        future = remaining.keys()
        new = {}
        for seen, n in states.items():
            for labels in family:
                union = seen | labels
                boundary = frozenset(union & future)
                score = n+len(union)-len(boundary)
                new[boundary] = max(score, new.get(boundary, -1))
        states = new
    return states[frozenset()]


def bits(x):
    while x:
        b = x & -x
        yield b.bit_length()-1
        x ^= b


def conflicts(edges, targets, handover=True):
    """Build prohibited pairs from the FULL DAG, including non-target events."""
    issues = [i for i, _ in targets]
    results = {r: j for j, (_, r) in enumerate(targets)}
    if len(results) != len(targets) or len(set(issues)) != len(issues) or set(issues) & results.keys():
        raise ValueError("split simultaneous events or assign unique identifiers")
    incoming = {v: set() for t in targets for v in t}
    for x,y in edges:
        incoming.setdefault(x, set())
        incoming.setdefault(y, set()).add(x)
    graph = TopologicalSorter(incoming)
    # Maintain bit masks of all prior target issues and returns.
    ancestry = {}
    pos = {v: i for i,v in enumerate(issues)}
    for v in graph.static_order():
        issued = returned = 0
        for parent in incoming[v]:
            ix, rx = ancestry[parent]
            issued |= ix
            returned |= rx
        if v in results:
            if not (issued >> results[v]) & 1:
                raise ValueError("missing issue -> return path")
            returned |= 1 << results[v]
        if v in pos:
            issued |= 1 << pos[v]
        ancestry[v] = issued, returned
    pred = [ancestry[v][1] for v in issues]
    deny = [0]*len(targets)
    for j, prior in enumerate(pred):
        if handover:
            blocked = 0
            for k in bits(prior):
                blocked |= pred[k]
        else:
            blocked = prior
        deny[j] |= blocked
        for i in bits(blocked):
            deny[i] |= 1 << j
    return deny


def graph_max(edges, targets, labels, handover=True, value=len):
    """Small-graph oracle via maximal compatible subsets, for monotone value."""
    if len(labels) != len(targets):
        raise ValueError("each read must have labels")
    all_nodes = (1 << len(targets))-1
    deny = conflicts(edges, targets, handover)
    neighbors = [all_nodes & ~(mask | (1 << i)) for i, mask in enumerate(deny)]
    def visit(covered, possible, seen):
        if not possible:
            return value(covered) if not seen else 0
        pivot = max(bits(possible | seen), key=lambda j: (possible & neighbors[j]).bit_count())
        best = 0
        for i in bits(possible & ~neighbors[pivot]):
            best = max(best, visit(covered | labels[i], possible & neighbors[i], seen & neighbors[i]))
            possible &= ~(1 << i)
            seen |= 1 << i
        return best
    return visit(frozenset(), all_nodes, 0)


def simultaneous_demand(windows, units):
    """Window union for each resource. Keys can be tag sets, slices or a single budget.

    Independent progress and no cross-warp aliases allow a sum of per-warp
    maxima *for each single resource*. Shared labels use the exact union DP.
    """
    totals = {}
    for key, labels in units.items():
        family = [{frozenset(win & labels) for win in warp} or {frozenset()} for warp in windows]
        totals[key] = independent(family)
    return totals


def placement(sectors, sectors_per_line, group, owner, ways, slots):
    """Max. number of useful sectors retained by two ideal packing models.

    group(line) returns the tag set. owner(set) returns its slice. ways and
    slots are maps indexed by set and slice. A slot stores one full line in
    the full-line model or sectors_per_line useful sectors in the other.
    """
    if not isinstance(sectors_per_line, int) or sectors_per_line <= 0:
        raise ValueError("positive sectors per line required")
    # Weights include only distinct useful sectors of a line.
    from collections import defaultdict
    loads = Counter(s//sectors_per_line for s in set(sectors))
    by_set, by_slice = defaultdict(list), defaultdict(list)
    for line, weight in loads.items():
        by_set[group(line)].append(weight)
    for g, weights in by_set.items():
        if ways[g] < 0 or slots[owner(g)] < 0:
            raise ValueError("negative capacity")
        by_slice[owner(g)].extend(sorted(weights, reverse=True)[:ways[g]])
    keep_whole = sum(sum(sorted(v, reverse=True)[:slots[s]]) for s,v in by_slice.items())
    keep_parts = sum(min(sum(v), slots[s]*sectors_per_line) for s,v in by_slice.items())
    return keep_whole, keep_parts
