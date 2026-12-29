"""Monotone transport of sector/line pairs within each declared scalar map.

Counts refer to logical instances. They imply bounds for every total number of
additional occurrences, not equality of warp execution counts on a device.
"""

from bisect import bisect_left
from collections import Counter, defaultdict
from dataclasses import replace
from fractions import Fraction

from .access_input import MaskedLaunch
from .request_geometry import _warp_coefficients


def le(left, right):
    return all(a <= b for a, b in zip(left, right, strict=True))


def transport(before, after):
    return shortage(before, after) is None


def shortage(before, after):
    """Match each candidate point to a distinct coordinatewise larger baseline.

    Process decreasing sector demand. Among available suppliers, take the
    smallest sufficient line count. A larger supplier in a feasible matching
    can be swapped with this one, since later sector demands can only shrink.
    Histograms are run-length encoded. Never expand a count into warp copies.
    """
    if before == after:
        return None
    if sum(before.values()) != sum(after.values()):
        return dict(before=sum(before.values()), after=sum(after.values()))
    stock = sorted(before.items())
    available = Counter()
    for (sectors, lines), need in sorted(after.items(), reverse=True):
        while stock and stock[-1][0][0] >= sectors:
            (_, height), count = stock.pop()
            available[height] += count
        heights = sorted(available)
        for h in heights[bisect_left(heights, lines) :]:
            copies = min(need, available[h])
            available[h] -= copies
            if not available[h]:
                del available[h]
            need -= copies
            if not need:
                break
        if need:
            return dict(sectors=sectors, lines=lines, unmatched=need)
    return None


def upper_sets(points):
    """Enumerate only upper sets of the changed support, for a selected proof."""
    above = {p: frozenset(q for q in points if le(p, q)) for p in points}
    below = {p: frozenset(q for q in points if le(q, p)) for p in points}
    stack = [(frozenset(points), frozenset())]
    while stack:
        todo, used = stack.pop()
        if not todo:
            if used:
                yield used
            continue
        p = min(todo)
        stack.append((todo - below[p], used))
        stack.append((todo - above[p], used | above[p]))


def radius(transitions):
    """Exact min N/P. None denotes infinity. Values below 1 exclude equal weights."""
    changes = [(b, y, n) for (b, y), n in transitions.items() if b != y and n]
    if all(le(y, b) for b, y, _ in changes):
        return None, None
    points = sorted({x for b, y, _ in changes for x in (b, y)})
    best = witness = None
    for u in upper_sets(points):
        bad = sum(n for b, y, n in changes if y in u and b not in u)
        if not bad:
            continue
        good = sum(n for b, y, n in changes if b in u and y not in u)
        r = Fraction(good, bad)
        if best is None or r < best:
            best = r
            witness = dict(up=sorted(u), increased=bad, decreased=good)
            if not best:
                break
    return best, witness


def guaranteed(transitions):
    limit = witness = None
    for key in sorted(transitions):
        r, w = radius(transitions[key])
        if r is not None and (limit is None or r < limit):
            limit = r
            witness = dict(group=key, **w)
    return limit, witness


def _streams(problem):
    """Keep one map per class, retaining empty lane slots and active masks."""
    source = problem.launch
    if isinstance(source, MaskedLaunch):
        for role in problem.masked_roles:
            yield role.items()
        return
    pieces = [
        (replace(phase, ops=(op,)),) for phase in source.phases for op in phase.ops
    ]
    if len(pieces) == 1:
        yield problem.warps.items()
        return
    for pieces_of_one in pieces:
        launch = replace(source, phases=pieces_of_one)
        yield _warp_coefficients(launch, problem.matrix, problem.line).items()


def trajectories(problem):
    """Direction, map ID, mask and a trajectory of (sector count, line count)."""
    q = problem.q
    u = problem.matrix.words_per_unit(problem.units.sector_bytes)
    width, base = problem.matrix.width, problem.base
    shapes = Counter()
    for role, stream in enumerate(_streams(problem)):
        for op, n in stream:
            mask = sum(1 << i for i, xy in enumerate(op.coords) if xy is not None)
            if not mask:
                continue
            points = set(op.coords) - {None}
            r, c = min(points)
            shift_r, shift_c = r // q * q, c // q * q
            coords = tuple(sorted((x - shift_r, y - shift_c) for x, y in points))
            shapes[op.kind, role, mask, coords] += n
    table = Counter()
    for (kind, role, mask, shape), n in shapes.items():
        seq = []
        for p in range(len(problem.a)):
            words = [base + r * (width + p) + c for r, c in shape]
            seq.append((len({v // u for v in words}), len({v // q for v in words})))
        table[kind, role, mask, tuple(seq)] += n
    for p, totals in enumerate(problem.a):
        for i, kind in enumerate(("ld", "st")):
            seen = tuple(
                sum(seq[p][k] * n for (d, _, _, seq), n in table.items() if d == kind)
                for k in (0, 1)
            )
            if seen != (totals[i], totals[4 + i]):
                raise ArithmeticError(
                    "map classes do not reproduce the scalar request totals"
                )
    return table


class RequestOrder:
    def __init__(self, problem):
        self.problem = problem
        self._table = None
        self.histograms = {}
        self.comparisons = {}

    @property
    def table(self):
        if self._table is None:
            self._table = trajectories(self.problem)
        return self._table

    def histogram(self, i):
        if i not in self.histograms:
            groups = defaultdict(Counter)
            for (kind, role, mask, seq), count in self.table.items():
                groups[kind, role][seq[i]] += count
            self.histograms[i] = dict(groups)
        return self.histograms[i]

    def better_or_equal(self, i, j):
        """True iff i is no more expensive than j for every monotone map charge."""
        if (i, j) in self.comparisons:
            return self.comparisons[i, j]
        obj = self.problem
        ok = le(obj.a[i], obj.a[j])
        if ok and not le(obj.columns[i], obj.columns[j]):
            a, b = self.histogram(i), self.histogram(j)
            ok = all(transport(b[key], a[key]) for key in a)
        self.comparisons[i, j] = ok
        return ok

    def equivalent(self, i, j):
        # A bijection with equal coordinate sums cannot lower either coordinate
        # on any matched pair. Hence equal six + one-way dominance is sufficient.
        return self.problem.a[i] == self.problem.a[j] and self.better_or_equal(i, j)

    def pointwise(self, i):
        return le(self.problem.columns[i], self.problem.columns[0])

    def proof(self, i):
        direct = self.pointwise(i)
        out = dict(
            per_request=direct,
            role_transport=self.better_or_equal(i, 0),
            thread_totals=le(self.problem.a[i][2:4], self.problem.a[0][2:4]),
            grew_sectors=0,
            grew_lines=0,
            ratio="inf",
            mask_ratio="inf",
        )
        if not direct:
            roles, masks = defaultdict(Counter), defaultdict(Counter)
            for (d, r, mask, seq), n in self.table.items():
                before, after = seq[0], seq[i]
                if before == after:
                    continue
                out["grew_sectors"] += n * (after[0] > before[0])
                out["grew_lines"] += n * (after[1] > before[1])
                roles[d, r][before, after] += n
                masks[d, r, mask][before, after] += n
            for label, transitions in (("ratio", roles), ("mask_ratio", masks)):
                limit, cut = guaranteed(transitions)
                out[label] = "inf" if limit is None else str(limit)
                if cut:
                    out[label + "_cut"] = dict(
                        group=list(cut["group"]),
                        up=[list(point) for point in cut["up"]],
                        increased=cut["increased"],
                        decreased=cut["decreased"],
                    )
                if (
                    label == "ratio"
                    and out["role_transport"]
                    and limit is not None
                    and limit < 1
                ):
                    raise ArithmeticError("transport failed its upper-set certificate")
        return out
