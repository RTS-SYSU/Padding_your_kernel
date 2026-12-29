"""Construct different completions of the *same* support.

A successful pair refutes identification. Neither witness chooses a layout.
These routines run after universal elimination, and only for unresolved cases.
"""

from itertools import combinations
from math import inf

from .certify.selector import select, sweep
from .concentration import excess


def _rank(obj, k, pads):
    line = obj.units.line_bytes
    scores = [0] * len(obj.a)
    for p in pads:
        scores[p] = max(
            (
                excess(labels, bucket=line, window=k * line, line_bytes=line)
                for _, labels in obj.labels(p)
            ),
            default=0,
        )
    return scores


def _regimes(a, peaks, d):
    return [
        dict(from_B=lo, until_B=None if hi == inf else hi, pad=p)
        for lo, hi, p in sweep(a, peaks, d)
    ]


def _window_example(obj, pool):
    """Two partial orders: serial per warp, or all target reads independent.

    No cross-warp constraint in either construction. They keep the same
    sequence of issued coordinates per warp. The maximum union then uses
    either one cut between consecutive reads or the full CTA. Both are
    mathematical completions, not inferred properties of a compiled loop.
    """
    row = obj.row
    if row is None or len(pool) < 2:
        return
    line = obj.units.line_bytes
    k = row.lanes
    # Score all six-component-eligible layouts at one possible partition.
    d = _rank(obj, k, pool)
    serialized = [line * row.chain_transition(p) for p in range(len(obj.a))]
    independent = [line * row.full(p) for p in range(len(obj.a))]
    if any(
        not lo <= x <= y <= hi
        for lo, x, y, hi in zip(obj.lower, serialized, independent, obj.ceiling, strict=True)
    ):
        raise ArithmeticError("row completions outside certified bounds")
    first = _regimes(obj.a, serialized, d)
    second = _regimes(obj.a, independent, d)
    if first == second:
        return
    return dict(
        varies="dependence",
        bucket_bytes=line,
        bucket_count=k,
        copies="one_per_request",
        per_warp_chain=first,
        no_return_edges=second,
        warp_threads=row.lanes,
        block_threads=row.threads,
        ordered_columns=row.columns,
        shared_across_layouts=True,
    )


def _extra_copies(obj, groups, baseline, pool):
    """First integer crossing when adding copies to one coefficient class.

    A comparison is a pair of affine differences. Its sign can change
    only at an integral root or immediately after a root. No guessed
    multiplier or cut-off is necessary. This is a witness search only.
    """
    a = obj.a
    zero = [0] * len(a)
    best = None
    for (kind, row), total in sorted(groups.items()):
        if len({row[i] for i in pool}) < 2:
            continue
        index = int(kind == "st")
        cuts = {1}
        for i, j in combinations(pool, 2):
            for col, metric in enumerate((index, index + 4)):
                slope = row[i][col] - row[j][col]
                if slope:
                    floor = (a[j][metric] - a[i][metric]) // slope
                    if floor > 0:
                        cuts.update((floor, floor + 1))
        for extra in sorted(cuts):
            if best and extra >= best["extra_copies"]:
                break
            weighted = []
            for i, old in enumerate(a):
                now = list(old)
                now[index] += row[i][0] * extra
                now[index + 4] += row[i][1] * extra
                weighted.append(tuple(now))
            other = select(weighted, zero, zero)[0]
            if baseline != other:
                best = dict(
                    varies="multiplicity",
                    kind=kind,
                    signature=[list(pair) for pair in row],
                    copies_before=total,
                    extra_copies=extra,
                    outcomes=[baseline, other],
                    min_scope="single_signature_increase_at_zero_excess_and_D",
                )
                if extra == 1:
                    return best
                break
    return best


def _cta_cover(obj, p, limit):
    """Find real distinct labels in one block until its union exceeds limit.

    The full rectangular CTA box alone could over-count. Only actual reads
    may witness a strict inequality. Failure is deliberately inconclusive.
    """
    from .model import Launch

    line = obj.units.line_bytes
    launch, m = obj.launch, obj.matrix
    if obj.method in ("cta_label_cut", "row_interval_cut") or not isinstance(launch, Launch):
        # The stored bound is an exact union over physical label sets.
        return obj.ceiling[p]
    if obj.row:
        return obj.row.full(p) * line
    x, y = launch.domain[0], launch.domain[2]
    nx, ny = launch.block

    def full_or_edge(start, length, end):
        first = (start + length - 1) // length
        return first if (first + 1) * length <= end else start // length

    cta = (full_or_edge(x, nx, launch.domain[1]), full_or_edge(y, ny, launch.domain[3]))
    q = m.words_per_unit(line)
    origin = m.base // m.element_bytes
    labels = set()
    for w in range(launch.warps):
        lanes = {xy for xy in launch.lanes(cta, w) if xy is not None}
        for phase in launch.phases:
            for op in phase.ops:
                if op.kind != "ld":
                    continue
                for xy in lanes:
                    r, c = op.point(*xy, 0)
                    step = int(op.row == "t") * (m.width + p) + int(op.col == "t")
                    start = origin + r * (m.width + p) + c
                    if step:
                        for t in range(phase.count):
                            labels.add((start + t * step) // q)
                            if len(labels) * line > limit:
                                return len(labels) * line
                    else:
                        labels.add(start // q)
                        if len(labels) * line > limit:
                            return len(labels) * line
    return len(labels) * line


def countermodels(obj, pool, groups, variable):
    """One-copy completions are counterexamples only, never a decision."""
    n = len(obj.a)
    if len(pool) <= 1:
        return []
    zero = [0] * n
    baseline, _, ties = select(obj.a, zero, zero)
    m, line = obj.matrix, obj.units.line_bytes
    # With this many one-line buckets no two distinct labels collide,
    # so D=0. This is one valid partition, not a hardware claim.
    span = (m.base + m.rows * (m.width + obj.max_pad) * m.element_bytes + line - 1) // line
    span = max(1, span)
    results = []
    # A single common chain per CTA is a possible completion. Its handover
    # cannot exceed two single reads. A row scan also admits independent
    # chains within each warp, for which the exact bound is known.
    serial = (
        max(obj.row.chain_transition(p) for p in pool) * line
        if obj.row
        else 2 * max(obj.one[p] for p in pool)
    )
    order = "per_warp_chain" if obj.row else "cta_chain"
    if len(ties) > 1:
        # Search distinguishable partitions on the scale of a single
        # request. No result of this search narrows the safe outer set.
        first = None
        for k in range(2, max(obj.largest) + 1):
            d = _rank(obj, k, ties)
            other = select(obj.a, zero, d)[0]
            if first is None:
                first = k, other, d
            elif other != first[1]:
                chosen = k, other, d
                break
        else:
            chosen = span, baseline, zero
        if first and chosen[1] != first[1]:
            (k0, p0, d0), (k1, p1, d1) = first, chosen
            results.append(
                dict(
                    varies="virtual_partition",
                    bucket_bytes=line,
                    bucket_counts=[k0, k1],
                    capacity_at_least_B=serial,
                    order=order,
                    copies="one_per_request",
                    outcomes=[p0, p1],
                    ties=list(ties),
                    first_D=[d0[p] for p in ties],
                    second_D=[d1[p] for p in ties],
                )
            )
        if not results and all(obj.largest[p] <= 2 and obj.consecutive[p] for p in ties):
            endpoints = [obj.pair_gcd(p) for p in ties]
            if all(g is not None for g in endpoints):
                for width in sorted({g for g in endpoints if g > 1}):
                    # Two buckets are enough. A pair crossing a boundary
                    # always changes the bucket index when K>1.
                    d = zero[:]
                    for p, g in zip(ties, endpoints, strict=True):
                        d[p] = int(g % width != 0)
                    other = select(obj.a, zero, d)[0]
                    if baseline != other:
                        results.append(
                            dict(
                                varies="virtual_width",
                                bucket_widths_B=[line, width * line],
                                bucket_count=2,
                                capacity_at_least_B=serial,
                                order=order,
                                copies="one_per_request",
                                boundary_gcd=endpoints,
                                outcomes=[baseline, other],
                                ties=list(ties),
                                first_D=[0] * len(ties),
                                second_D=[d[p] for p in ties],
                            )
                        )
                        break
    if variable:
        example = _extra_copies(obj, groups, baseline, pool)
        if example:
            results.append(
                dict(
                    example,
                    bucket_bytes=line,
                    bucket_count=span,
                    order=order,
                    capacity_at_least_B=serial,
                )
            )
    row_pair = _window_example(obj, pool)
    if row_pair:
        results.append(row_pair)
    elif max(obj.one):
        # A total order has at most two consecutive reads in a handover.
        # Relax only at one pitch, leaving that pitch's whole CTA eligible.
        # At the indicated capacities every other excess is zero. The exact
        # positive excess of that pitch therefore cannot affect the result.
        upper = 2 * max(obj.one[p] for p in pool)
        # Layouts excluded by geometry cannot affect either completion.
        if obj.ceiling[baseline] > upper:
            achieved = _cta_cover(obj, baseline, upper)
            if achieved > upper:
                z = zero[:]
                z[baseline] = 1
                other = select(obj.a, z, zero)[0]
                if other != baseline:
                    results.append(
                        dict(
                            varies="layout_specific_dependence",
                            bucket_bytes=line,
                            bucket_count=span,
                            full_at_pad=baseline,
                            from_B=upper,
                            until_B=achieved,
                            copies="one_per_request",
                            outcomes=[baseline, other],
                            shared_across_layouts=False,
                        )
                    )
    return results
