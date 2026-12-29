"""Row-pitch geometry on copies of the same logical read in distinct warps.

All quantities are structural. In particular, removing a first occurrence is
a set operation, with no assumption that subsequent reads actually hit L1.
"""

from collections import Counter
from dataclasses import replace

from .access_input import MaskedLaunch
from .common_windows import _pairs
from .index_demand import no_worse, data as resource_data
from .ranking import rank
from .grouping import _ctas, _period, _runs, read_classes


def _relative(points, q):
    """Only for single-request statistics, *after* establishing equality."""
    r0 = min(r for r, _ in points) // q * q
    c0 = min(c for _, c in points) // q * q
    return tuple(sorted((r - r0, c - c0) for r, c in points))


def _group(warps, q, count, totals):
    # One entry per active physical warp, at one map index in one CTA.
    for pts, m in Counter(warps).items():
        if pts:
            totals[_relative(pts, q), m] += count


def copies(launch, q):
    """Count sets of identical coordinates before any phase compression."""
    totals = Counter()
    if isinstance(launch, MaskedLaunch):
        for count, ops in launch.phases:
            for op in ops:
                if op.kind != "ld":
                    continue
                part = replace(launch, phases=((count, (op,)),))
                for _, steps, multiplicity in part.representative_blocks(q*launch.matrix.element_bytes, allow_empty=True):
                    for step in steps:
                        _group((frozenset(w.coords) - {None} for _, w in step), q, multiplicity, totals)
        return totals

    for phase in launch.phases:
        for op in phase.ops:
            if op.kind != "ld":
                continue
            origins = Counter()
            for cta, n in _ctas(launch, [op], q):
                groups = (
                    frozenset(op.point(*xy, 0) for xy in launch.lanes(cta, w) if xy is not None)
                    for w in range(launch.warps)
                )
                _group(groups, q, n, origins)
            # The same translation in t applies to every warp in this map.
            dr, dc = op.shift("t")
            for t, n in _runs(0, phase.count, _period([op], "t", q)):
                for (pts, m), count in origins.items():
                    shifted = tuple((r + dr * t, c + dc * t) for r, c in pts)
                    totals[_relative(shifted, q), m] += n * count
    return totals


def _sectors(points, base, width, p, u):
    return tuple((base + r * (width + p) + c) // u for r, c in points)


def peak_limit(m, peak):
    """Largest integer h for which m*h < (m-1)*peak, including m=1."""
    return peak - 1 - peak // m


def _residue_proof(shapes, residue, base, width, q, u, reference):
    """Universal subset protection and an existential gain for each comparator.

    Use one point per pad0 sector. The full CTA bijection is proved separately
    before any choice. A lift by q words cannot change these positions.
    """
    b = q // u
    gains = {}
    for points, m, zero, old, first, prior in shapes:
        current = tuple(((base + r * (width + residue) + c) % q) // u for r, c in points)
        if not refines(zero, old, current, b):
            return None
        if m == 1:
            continue
        peak = max(Counter(current).values())
        for against, before in ((reference, prior), (0, first)):
            if against in gains or peak > peak_limit(m, before):
                continue
            gains[against] = dict(
                against_pad=against,
                warps=m,
                sectors=len(points),
                relative_sector_points=[list(pt) for pt in points],
                peak=before,
                selected_peak=peak,
                ideal=(len(points) + b - 1) // b,
                peak_limit=peak_limit(m, before),
                repeat_lower=(m - 1) * before,
                full_upper=m * peak,
            )
    return gains


def refines(zero, reference, candidate, b):
    """Each new position must determine a unique old position in both layouts.

    All tuples use the same coordinate order. The sector bijections needed
    for this test are proved separately, over the entire CTA.
    """
    sources = {}
    for z, ref, tag in zip(zero, reference, candidate, strict=True):
        pair = z % b, ref % b
        if sources.setdefault(tag % b, pair) != pair:
            return False
    return True


def _read_sets(problem, step):
    """One support per CTA class. With aligned pitches, collapse sectors early."""
    launch = problem.launch

    def canonical(r, c):
        return r, c // step * step

    if isinstance(launch, MaskedLaunch):
        for i, block in enumerate(problem.masked_reads):
            if hasattr(block, "segments"):
                yield i, sorted({(r, c) for r,a,b in block.segments() for c in range(a//step*step,b+1,step)})
            else:
                yield i, sorted({canonical(*xy) for op in block for xy in op.coords if xy is not None})
        return
    reads = _reads(launch)
    ops = tuple(op for _, op in reads)
    for cta, _ in read_classes(launch, problem.matrix, ops, problem.line):
        lanes = [xy for w in range(launch.warps) for xy in launch.lanes(cta, w) if xy is not None]
        support = set()
        for length, op in reads:
            dr, dc = op.shift("t")
            starts = {op.point(*xy, 0) for xy in lanes}
            if (dr, dc) == (0, 1):
                for r, c in starts:
                    support.update((r, j) for j in range(c // step * step, c + length, step))
            elif dc:
                support.update(
                    canonical(r + dr * t, c + dc * t) for r, c in starts for t in range(length)
                )
            else:
                starts = {canonical(r, c) for r, c in starts}
                if dr:
                    support.update((r + dr * t, c) for r, c in starts for t in range(length))
                else:
                    support.update(starts)
        yield cta, sorted(support)


def _reads(launch):
    return [(phase.count, op) for phase in launch.phases for op in phase.ops if op.kind == "ld"]


def same_partition(left, right):
    """For sorted coordinates, equal tag runs iff sector partitions coincide."""
    a = b = None
    for x, y in zip(left, right, strict=True):
        if (x == a) != (y == b):
            return False
        a, b = x, y
    return True


def split_matching(old, new):
    """Exact maximum excess over arbitrary coordinate subsets for a CTA.

    Each old tag may split into at most two. Monotone addresses order the
    resulting edges by both endpoints. Greedy disjoint edges are a maximum
    matching. Block unmatched split tags for a whole-request witness.
    """
    pairs = {}
    for x, y in zip(old, new, strict=True):
        if x not in pairs:
            pairs[x] = (y, y)
        elif y != pairs[x][1]:
            first, last = pairs[x]
            if first != last:
                return None
            pairs[x] = (first, y)
    size, last, blocked = 0, None, set()
    for x, (lo, hi) in pairs.items():
        if lo != hi:
            if lo == last:
                blocked.add(x)
            else:
                size += 1
                last = hi
    return size, blocked


def _whole_window(problem, p, block, blocked):
    """Construct a legal subset of complete requests, not isolated lanes."""
    if isinstance(problem.launch, MaskedLaunch):
        pairs = (
            (op.touched(0, problem.line), op.touched(p, problem.line))
            for op in problem.masked_reads[block]
        )
    else:
        pairs = _pairs(
            problem.launch,
            block,
            _reads(problem.launch),
            problem.base,
            problem.matrix.width,
            problem.q,
            p,
        )
    zero, candidate = set(), set()
    for x, y in pairs:
        if blocked.isdisjoint(x):
            zero.update(x)
            candidate.update(y)
    return len(zero), len(candidate)


def _bounds(problem, reference, indices, u, b):
    """Filter changing sector partitions. Bound nonzero line excesses in tags.

    The common-subset test stays exact. Only for a growing read window
    is the one-extra-tag condition necessary.
    """
    strict = {i: problem.allowed(i) for i in indices}
    bounds = {i: (0, None, None) for i in indices}
    width, base = problem.matrix.width, problem.base
    aligned = base % u == width % u == reference % u == 0 and all(i % u == 0 for i in indices)
    if aligned and all(strict.values()):
        return bounds, "sector_translation"
    for block, pts in _read_sets(problem, u if aligned else 1):
        if not bounds:
            break
        zero = _sectors(pts, base, width, 0, u)
        if (
            not aligned
            and reference
            and not same_partition(zero, _sectors(pts, base, width, reference, u))
        ):
            return {}, "reference_changes_sector_partition"
        old = [z // b for z in zero]
        for i in tuple(bounds):
            candidate = _sectors(pts, base, width, i, u)
            if not aligned and not same_partition(zero, candidate):
                del bounds[i]
                continue
            if strict[i]:
                continue
            result = split_matching(old, (z // b for z in candidate))
            if result is None:
                del bounds[i]
            elif result[0] > bounds[i][0]:
                bounds[i] = result[0], block, result[1]
    return bounds, "sector_translation" if aligned else "cta_sector_partitions"


def refine(problem, reference, *, zero_only=False):
    """Refine the V/Q/D representative without changing its request counts."""
    mtx, q = problem.matrix, problem.q
    u = mtx.words_per_unit(problem.units.sector_bytes)
    b = q // u
    report = dict(
        reference_pad=reference,
        reference_D=problem.score(reference),
        sector_elements=u,
        positions_per_line=b,
        changed=False,
    )

    def keep(reason):
        return reference, dict(report, reason=reason)

    if problem.max_pad == 0 or b == 1 or problem.k == 1:
        return keep("no_position_choice")
    if any(op.kind != "ld" for op in problem.warps):
        return keep("not_read_only")

    if not hasattr(problem, "_profiles"):
        problem._profiles = (
            problem.read_copies if isinstance(problem.launch, MaskedLaunch)
            else copies(problem.launch, q)
        )
    profiles = problem._profiles
    if sum(m * count for (_, m), count in profiles.items()) != sum(problem.warps.values()):
        raise ArithmeticError("warp grouping changed the number of requests")
    base, width = problem.base, mtx.width
    # The subset condition is independent of m. For identical relative
    # coordinates the strict limit is nondecreasing in m, so keep the
    # largest *observed* multiplicity, never the sum across classes.
    grouped = {}
    for (pts, m), count in profiles.items():
        grouped.setdefault(pts, {})[m] = count
    shapes = []
    classes = Counter()
    for pts, multiplicities in sorted(grouped.items()):
        zero = _sectors(pts, base, width, 0, u)
        old = _sectors(pts, base, width, reference, u)
        if not same_partition(zero, old):
            return keep("reference_changes_sector_partition")
        ids = [j for j, z in enumerate(zero) if not j or z != zero[j - 1]]
        # Every layout still has to preserve the partition across the CTA.
        points = tuple(pts[j] for j in ids)
        start = tuple(zero[j] % b for j in ids)
        prior = tuple(old[j] % b for j in ids)
        peak = max(Counter(prior).values())
        n = len(points)
        ideal = (n + b - 1) // b
        shapes.append(
            (points, max(multiplicities), start, prior, max(Counter(start).values()), peak)
        )
        if peak != ideal:
            for m, count in multiplicities.items():
                classes[m, n, peak, ideal] += count
    report["imbalanced"] = [
        dict(
            warps=m,
            sectors=n,
            peak=peak,
            ideal=ideal,
            classes=count,
            repeat_lower=(m - 1) * peak,
            peak_limit=peak_limit(m, peak),
        )
        for (m, n, peak, ideal), count in sorted(classes.items())
    ]
    if not classes:
        return keep("already_balanced")
    if not any(ideal <= peak_limit(m, peak) for m, _, peak, ideal in classes):
        return keep("no_strict_repeat_improvement")

    ref = problem.columns[problem.index(reference)]
    # For p>=q distinct rows share no line. Keep the whole first unshared
    # period, since dropping back to p<q might change the equality guards.
    limit = problem.limit
    report["search_limit"] = limit
    # Each index preserves the two partitions, cardinalities and common
    # windows. D is computed for the actual lift, not for the index.
    indices = {}
    residues = {}
    rejected = Counter()
    for i in ((0,) if zero_only else range(1, len(problem.a))):
        if problem.columns[i] != ref:
            rejected["request_or_thread_count"] += 1
            continue
        r = i % q
        if r not in residues:
            residues[r] = _residue_proof(shapes, r, base, width, q, u, reference)
        gains = residues[r]
        if gains is None:
            rejected["position_merge"] += 1
        elif reference not in gains:
            rejected["no_reference_gain"] += 1
        elif i and 0 not in gains:
            rejected["no_baseline_gain"] += 1
        else:
            candidates = []
            for p in problem.lifts(i):
                if not p or no_worse(problem.index_score(p), problem.index_score(0)):
                    candidates.append(p)
            if candidates:
                indices[i] = candidates
            else:
                rejected["line_discrepancy"] += 1
    report["rejected_indices"] = dict(rejected)
    if not indices:
        return keep("no_proved_position_gain")
    bounds, certificate = _bounds(problem, reference, indices, u, b)
    if len(indices) > len(bounds):
        report["rejected_indices"]["sector_or_line_partition"] = len(indices) - len(bounds)
    if not bounds:
        return keep("no_certified_partition")
    line = problem.line
    candidates = []
    for idx, (cost, _, _) in bounds.items():
        feasible = [p for p in indices[idx] if problem.reads.assess(p, cost)[0]]
        if len(indices[idx]) > len(feasible):
            key = "placement"
            report["rejected_indices"][key] = (
                report["rejected_indices"].get(key, 0) + len(indices[idx]) - len(feasible)
            )
        candidates.extend((cost * line, problem.score(p), p) for p in feasible)
    if not candidates:
        return keep("no_position_placement")
    candidates.sort()
    upper = candidates[0][0]
    pad = 0 if zero_only else rank(problem, "H", {p: cost//line for cost, _, p in candidates})
    i = problem.index(pad)
    lower = 0
    if not problem.allowed(pad):
        # The first witness from the strict test is enough to prove a loss.
        # Try to attain the matching bound with complete requests as well.
        _, block, blocked = bounds[i]
        if not upper:
            raise ArithmeticError("a violating window has no split tag")
        witness = _whole_window(problem, i, block, blocked)
        a, z = max((problem.windows[i], witness), key=lambda pair: pair[1] - pair[0])
        lower = (z - a) * line
        if not 0 < lower <= upper:
            raise ArithmeticError("inconsistent common window bounds")
        report["window_witness"] = dict(pad=pad, baseline_B=a * line, candidate_B=z * line)
        if witness == (a, z):
            cta = problem.masked_ctas[block] if isinstance(problem.launch, MaskedLaunch) else block
            report["window_witness_basis"] = dict(
                rule="exclude_unmatched_split_tags", cta=list(cta)
            )
        else:
            report["window_witness_basis"] = {"rule": "first_common_window_violation"}
    report.update(
        changed=True,
        reason="replicated_positions",
        strict_witnesses=[residues[pad % q][x] for x in sorted({reference, 0} - {pad})],
        sector_bijection=certificate,
        all_common_sector_masks=True,
        window_lower_B=lower,
        window_upper_B=upper,
        candidates=[
            dict(
                pad=p,
                D=score,
                window_upper_B=cost,
                resource_D=resource_data(problem.index_score(p)),
            )
            for cost, score, p in candidates
        ],
    )
    return pad, report
