"""Common-window thresholds, cardinality envelopes and all-budget placement.

Only read requests enter Q. Time order, L1 occupancy, actual hits and the
number of resident CTAs are never inferred from address geometry.
"""

from collections import defaultdict
from functools import lru_cache

from .access_input import MaskedLaunch
from .common_windows import _pairs
from .grouping import translated_blocks
from .placement import Pressure, placement


def unions(pairs, mask):
    old = set()
    new = set()
    for i, (a, b) in enumerate(pairs):
        if mask >> i & 1:
            old.update(a)
            new.update(b)
    return old, new


def components(pairs):
    """Connect requests on any shared label on either side."""
    owner = {}
    parent = list(range(len(pairs)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, pair in enumerate(pairs):
        for side, labels in enumerate(pair):
            for label in labels:
                j = owner.setdefault((side, label), i)
                a, b = root(i), root(j)
                if a != b:
                    parent[a] = b
    pieces = defaultdict(list)
    for i in range(len(pairs)):
        pieces[root(i)].append(i)
    return pieces.values()


def frontier(triples):
    """Pareto prune only complete, independent components, never partial unions."""
    by_old = {}
    for a, b, w in triples:
        if a not in by_old or by_old[a][0] < b:
            by_old[a] = b, w
    out = []
    for a in sorted(by_old):
        b, w = by_old[a]
        if not out or out[-1][1] < b:
            out.append((a, b, w))
    return out


def encode(pairs):
    # Locally relabel so that identical small components share a memo entry.
    codes = [{}, {}]
    return tuple(
        tuple(
            sum(1 << codes[j].setdefault(z, len(codes[j])) for z in sorted(seq))
            for j, seq in enumerate(pair)
        )
        for pair in pairs
    )


def _later(stream):
    """Bit sets of all labels that occur strictly after each step."""
    result = [0] * len(stream)
    remaining = 0
    for i in range(len(stream) - 1, -1, -1):
        result[i] = remaining
        remaining |= stream[i]
    return result


@lru_cache(maxsize=4096)
def piece(points):
    """Exact non-dominated pairs of union sizes with request bitset witnesses.

    A label that has its last occurrence can be forgotten. For the same two
    live sets and old count, the largest new count dominates all others:
    subsequent choices add the same increments to both coordinates.
    """
    left = _later([a for a, b in points])
    right = _later([b for a, b in points])
    states = {(0, 0, 0): (0, 0)}
    for i, (x, y) in enumerate(points):
        nxt = {}
        for (u, v, a), (b, w) in states.items():

            def offer(index, size, witness):
                if index not in nxt or nxt[index][0] < size:
                    nxt[index] = (size, witness)

            offer((u & left[i], v & right[i], a), b, w)
            offer(
                ((u | x) & left[i], (v | y) & right[i], a + (x & ~u).bit_count()),
                b + (y & ~v).bit_count(),
                w | (1 << i),
            )
        states = nxt
    return frontier((a, b, w) for (_, _, a), (b, w) in states.items())


def max_required(pairs):
    """Return (critical candidate labels, baseline there, selected bitset)."""
    if not pairs:
        return 0, 0, 0
    all_bits = (1 << len(pairs)) - 1
    old, new = unions(pairs, all_bits)
    if len(new) > len(old):
        return len(new), len(old), all_bits
    if all(len(b) == 0 for a, b in pairs):
        return 0, 0, 0
    combined = [(0, 0, 0)]
    for ids in components(pairs):
        small = piece(encode([pairs[i] for i in ids]))
        mapped = [(a, b, sum(1 << idx for j, idx in enumerate(ids) if w >> j & 1)) for a, b, w in small]
        combined = frontier((a + x, b + y, m | n) for a, b, m in combined for x, y, n in mapped)
    result = max(((b, a, w) for a, b, w in combined if b > a), default=(0, 0, 0))
    b, a, w = result
    assert tuple(map(len, unions(pairs, w))) == (a, b)
    return result


@lru_cache(maxsize=4096)
def coverage_piece(encoded):
    """Only future labels can change marginal coverage. Closed labels count once."""
    masks = [x for (x,) in encoded]
    states = {(0, 0): 0}
    for m, remaining in zip(masks, _later(masks), strict=True):
        nxt = {}
        for (active, count), size in states.items():
            skip = (active & remaining, count)
            take = ((active | m) & remaining, count + 1)
            nxt[skip] = max(nxt.get(skip, 0), size)
            nxt[take] = max(nxt.get(take, 0), size + (m & ~active).bit_count())
        states = nxt
    # At most j requests, including the empty set. Adding a request cannot
    # decrease its coverage, hence exactly j suffices inside this component.
    return [states[0, j] for j in range(len(masks) + 1)]


def coverage(requests):
    """Maximum distinct labels touched by at most j requests in this CTA."""
    # Multiple identical sets cannot help an "at most j" coverage problem.
    # Independent components with nonincreasing marginal coverage have an
    # exact sorted-merge convolution. General components still use dynamic
    # programming; assuming every such curve concave would be incorrect.
    parts = tuple((a,) for a in dict.fromkeys(map(frozenset, requests)))
    gains = []
    rest = []
    for ids in components(parts):
        small = coverage_piece(encode([parts[i] for i in ids]))
        delta = [y - x for x, y in zip(small, small[1:])]
        if any(x < y for x, y in zip(delta, delta[1:])):
            rest.append(small)
        else:
            gains.extend(delta)
    upper = [0]
    for gain in sorted(gains, reverse=True):
        upper.append(upper[-1] + gain)
    for small in rest:
        new = [0] * (len(upper) + len(small) - 1)
        for i, x in enumerate(upper):
            for j, y in enumerate(small):
                new[i + j] = max(new[i + j], x + y)
        upper = new
    upper.extend([upper[-1]] * (len(requests) + 1 - len(upper)))
    assert upper[-1] == len(set().union(*requests))
    return upper


def largest(cur, nxt):
    if not cur:
        return list(nxt)
    size = max(len(cur), len(nxt))
    return [max(cur[min(i, len(cur) - 1)], nxt[min(i, len(nxt) - 1)]) for i in range(size)]


def _segments(obj, reads, block):
    """Exact full-CTA union. Distinct axes range independently on a rectangle."""
    nx,ny = obj.launch.block
    x0,x1,y0,y1 = obj.launch.domain
    x,y = block[0]*nx,block[1]*ny
    lo = max(x,x0),max(y,y0)
    hi = min(x+nx,x1)-1,min(y+ny,y1)-1
    if lo[0]>hi[0] or lo[1]>hi[1]:
        return
    for length, op in reads:
        a,c = op.point(*lo,0)
        b,d = op.point(*hi,length-1)
        if op.row==op.col and isinstance(op.row,str):
            for i in range(b-a+1):
                yield a+i,c+i,c+i
        else:
            for r in range(a,b+1):
                yield r,c,d


def _compact(segments, q):
    """Translation by whole lines works at every pitch and rotates resources."""
    merged = []
    for r, lo, hi in sorted(set(segments)):
        if merged and merged[-1][0] == r and lo <= merged[-1][2] + 1:
            merged[-1] = (r, merged[-1][1], max(hi, merged[-1][2]))
        else:
            merged.append((r, lo, hi))
    if not merged:
        return ()
    r0 = merged[0][0] // q * q
    c0 = merged[0][1] // q * q
    return tuple((r - r0, x - c0, y - c0) for r, x, y in merged)


def maximal_supports(supports, q):
    """Drop certified subsets for *independent maxima* only.

    Prefix/suffix matching is sufficient, never required. A common multiple
    of q in rows and columns translates every layout by whole lines. The full
    count and both placement deficits are monotone in set inclusion. Actual
    requests stay in blocks() for cardinality curves and paired witnesses.
    """
    anchors = {}
    for row in sorted(set(supports), key=lambda s: (-len(s), s)):
        for end in (0, -1):
            r, x, _ = row[end]
            key = (end, r % q, x % q)
            larger = anchors.setdefault(key, row)
            if larger is row:
                continue
            dr, dc = larger[end][0] - r, larger[end][1] - x
            other = larger[:len(row)] if end == 0 else larger[-len(row):]
            if all(r+dr == s and lo+dc == a and hi+dc == b
                   for (r,lo,hi),(s,a,b) in zip(row,other,strict=True)):
                break
        else:
            yield row


def _spans(segments, base, pitch, q):
    """Disjoint label intervals in sorted order. Retain gaps and true row pitch."""
    spans = []
    for r, lo, hi in segments:
        start = base + r * pitch
        left, right = (start + lo) // q, (start + hi) // q
        if spans and left <= spans[-1][1] + 1:
            spans[-1] = (spans[-1][0], max(spans[-1][1], right))
        else:
            spans.append((left, right))
    off = spans[0][0]
    return tuple((x - off, y - off) for x, y in spans)


def _count(spans):
    return sum(y - x + 1 for x, y in spans)


def largest_growth(pairs):
    """Maximize the additive size difference independently in each component."""
    delta = mask = 0
    for ids in components(pairs):
        options = piece(encode([pairs[i] for i in ids]))
        a, b, mask_local = max(options, key=lambda e: e[1] - e[0])
        if b > a:
            delta += b - a
            mask |= sum(1 << idx for j, idx in enumerate(ids) if mask_local >> j & 1)
    return delta, mask


def _witness(block, pairs, mask):
    a, b = unions(pairs, mask)
    return dict(
        block=list(block),
        request_count=len(pairs),
        mask=hex(mask),
        baseline_lines=len(a),
        candidate_lines=len(b),
    )


class WindowOrder:
    def __init__(self, problem):
        self.obj = problem
        self._coverage = {}
        self._metrics = {}
        self._full = {}
        self._base_pressure = None
        self._placements = {}
        self._blocks = None
        self.masked = isinstance(problem.launch, MaskedLaunch)
        self.has_reads = any(op.kind == "ld" for op in problem.warps)

    def blocks(self):
        if self._blocks is None:
            obj = self.obj
            self._blocks = []
            if self.masked:
                for bid, ops in zip(obj.masked_ctas, obj.masked_reads, strict=True):
                    if ops:
                        segments = ops.segments() if hasattr(ops, "segments") else (
                            (pt[0], pt[1], pt[1]) for op in ops for pt in op.coords if pt is not None
                        )
                        self._blocks.append((bid, _compact(segments, obj.q), ops))
            else:
                reads = [
                    (phase.count, op)
                    for phase in obj.launch.phases
                    for op in phase.ops
                    if op.kind == "ld"
                ]
                if reads:
                    for bid in translated_blocks(obj.launch, [op for _, op in reads], obj.q):
                        support = _compact(_segments(obj, reads, bid), obj.q)
                        if support:
                            self._blocks.append((bid, support, reads))
            self._supports = tuple(maximal_supports((row[1] for row in self._blocks), obj.q))
            # At most one logical point per old line forbids any increase
            # on every common subset, including across repeated requests.
            self.injective = all(
                sum(hi-lo+1 for _,lo,hi in row) == _count(self._shape(row,0))
                for row in self._supports
            )
        return self._blocks

    def pairs(self, entry, p):
        bid, _, items = entry
        obj = self.obj
        if self.masked:
            return tuple(
                (frozenset(w.touched(0, obj.line)), frozenset(w.touched(p, obj.line))) for w in items
            )
        return tuple(_pairs(obj.launch, bid, items, obj.base, obj.matrix.width, obj.q, p))

    def _shape(self, support, p):
        obj = self.obj
        return _spans(support, obj.base, obj.matrix.width + p, obj.q)

    def full(self, p):
        i = self.obj.index(p)
        if i not in self._full:
            self.blocks()
            self._full[i] = max((_count(self._shape(row, i)) for row in self._supports), default=0)
        return self._full[i]

    def _profile(self, p):
        self.blocks()
        return Pressure.from_spans((self._shape(row, p) for row in self._supports),
                                   self.obj.hardware)

    def resources(self, p):
        if not self.has_reads:
            return None
        if p not in self._placements:
            if self._base_pressure is None:
                self._base_pressure = self._profile(0)
            c = self._profile(p) if p else self._base_pressure
            if c.total != self.full(p):
                raise ArithmeticError("translated read supports changed full coverage")
            tests = placement(self._base_pressure, c)
            self._placements[p] = tests
        return self._placements[p]

    def _compare_cardinality(self, i):
        if i in self._metrics:
            return self._metrics[i]
        old, new = self.full(0), self.full(i)
        if new > old:
            metric = dict(method="full", witness_delta=new - old, at="full")
        elif self.obj.allowed(i):
            metric = dict(method="common_windows", max_delta=0, at=0)
        else:
            b, c = [], []
            for entry in self.blocks():
                pairs = self.pairs(entry, i)
                if 0 not in self._coverage:
                    b = largest(b, coverage([x for x, y in pairs]))
                c = largest(c, coverage([y for x, y in pairs]))
            b = self._coverage.setdefault(0, b)
            if not c or c[-1] != new or b[-1] != old:
                raise ArithmeticError("cardinality curves disagree with full read projections")
            gap = [y - x for x, y in zip(b, c, strict=True)]
            j = max(range(len(gap)), key=gap.__getitem__)
            metric = dict(
                method="all_cardinalities",
                max_delta=gap[j],
                at=j,
                request_budget=len(c) - 1,
                peak_threshold_lines=max((y for x, y in zip(b, c, strict=True) if y > x), default=0),
            )
        self._metrics[i] = dict(metric, base_lines=old, candidate_lines=new)
        return self._metrics[i]

    def assess(self, p, allowance=0):
        """B=0 in the primary domain. H supplies a proved split bound in lines."""
        if not self.has_reads:
            return True, dict(method="no_reads", max_delta=0, base_lines=0, candidate_lines=0), None
        if p == 0:
            return True, dict(method="identical_layout", max_delta=0), None
        if allowance:
            # The matching proof already covers all subsets, hence every j.
            metric = dict(
                method="replicated_bound",
                upper_delta=allowance,
                base_lines=self.full(0),
                candidate_lines=self.full(p),
            )
        else:
            metric = self._compare_cardinality(self.obj.index(p))
            if metric["method"] == "full" or metric["max_delta"] > 0:
                return False, metric, None
        tests = self.resources(p)
        ok = all(tests[m]["max_delta"] <= allowance for m in ("mod", "permutation"))
        return ok, metric, tests

    def proof(self, p, positions):
        allowance = positions.get("window_upper_B", 0) // self.obj.line
        ok, metric, tests = self.assess(p, allowance)
        if not ok:
            raise ArithmeticError("final layout fails the resource inequalities")
        direct = not p or self.obj.allowed(p)
        details = dict(
            cardinality=metric,
            placement=tests,
            allowance_lines=allowance,
            all_common=direct,
            threshold_lines=0,
            threshold_B=0,
            lower_B=0,
            upper_B=0,
        )
        if direct:
            return details
        # Recover the exact minimum common capacity, not just an offending
        # pair. Search largest full unions first, including the true CTA ID.
        theta = 0
        witness = None
        growth = None
        delta = 0
        ordered = sorted(
            ((_count(self._shape(row[1], p)), j) for j, row in enumerate(self.blocks())),
            key=lambda t: -t[0],
        )
        for size, j in ordered:
            if size <= theta and positions["changed"]:
                break
            row = self.blocks()[j]
            pairs = self.pairs(row, p)
            if size > theta:
                y, _, mask = max_required(pairs)
                if y > theta:
                    theta = y
                    witness = _witness(row[0], pairs, mask)
            if not positions["changed"]:
                size_delta, mask = largest_growth(pairs)
                if size_delta > delta:
                    delta = size_delta
                    growth = _witness(row[0], pairs, mask)
        if not theta:
            raise ArithmeticError("a growing common window must have a positive threshold")
        lower = positions.get("window_lower_B", delta * self.obj.line)
        upper = positions.get("window_upper_B", delta * self.obj.line)
        if not 0 < lower <= upper:
            raise ArithmeticError("invalid common-window difference")
        details.update(
            threshold_lines=theta,
            threshold_B=theta * self.obj.line,
            witness=witness,
            lower_B=lower,
            upper_B=upper,
        )
        if growth is not None:
            if growth["candidate_lines"] - growth["baseline_lines"] != delta:
                raise ArithmeticError("invalid maximum-growth window")
            details["growth_witness"] = growth
        return details
