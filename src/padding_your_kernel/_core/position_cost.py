"""Simultaneous geometric minima over all strict pure-read improvements."""

from collections import Counter, defaultdict
from .index_demand import data, no_worse
from .read_positions import same_partition
from .incidence import blocks
from . import position_order as positions
from itertools import groupby


def bound(old_new, witness=False):
    """Input in address order. Degree-one groups never improve the maximum.

    The only interaction left is a shared endpoint of consecutive split
    groups. Save one back pointer per state only when a witness is needed.
    """
    previous = None
    end = None
    total = single = take = skip = 0
    trace = []
    max_degree = 0
    for old, entries in groupby(old_new, key=lambda pair: pair[0]):
        assert previous is None or old > previous
        previous = old
        lo = hi = None
        degree = 0
        for _, y in entries:
            if hi is None:
                lo = y
            else:
                assert y >= hi
            if y != hi:
                degree += 1
                hi = y
        assert end is None or lo >= end
        max_degree = max(max_degree, degree)
        total += 1
        if degree == 1:
            single += 1
            continue
        clash = int(lo == end)
        if witness:
            trace.append((old, take > skip, take - clash > skip))
        skip, take = max(skip, take), degree - 1 + max(skip, take - clash)
        end = hi
    out = dict(
        lines=total, split=total - single, largest_image=max_degree, B=max(skip, take)
    )
    if witness:
        choice = take > skip
        selected = []
        for x, without, with_current in reversed(trace):
            if choice:
                selected.append(x)
            choice = with_current if choice else without
        out["selected_old_lines"] = selected[::-1]
    return out


def repeat_split(repeated, new_sector, sectors_per_line):
    """Test on baseline sector IDs present in two or more distinct requests."""
    first = {}
    for s in repeated:
        before = s // sectors_per_line
        after = new_sector[s] // sectors_per_line
        a, y = first.setdefault(before, (s, after))
        if y != after:
            return dict(sectors=[a, s], old_line=before, new_lines=[y, after])
    return None


def burden(incidence, new_sector, sectors_per_line):
    """Sum of positive increments. Incidence retains request multiplicity."""
    return sum(
        copies
        * max(
            0,
            len({new_sector[s] // sectors_per_line for s in ids})
            - len({s // sectors_per_line for s in ids}),
        )
        for ids, copies in incidence.items()
    )


def joint(costs):
    if not costs:
        return None, []
    minimum = tuple(min(column) for column in zip(*costs.values(), strict=True))
    return minimum, sorted(i for i, x in costs.items() if tuple(x) == minimum)


def uniform(obj, u):
    """A lower bound for the envelopes at every k when sectors are preserved."""
    b = obj.q // u
    for op in obj.warps:
        ids = {
            (obj.base + r * obj.matrix.width + c) // u
            for r, c in set(op.coords) - {None}
        }
        if ids and b * max(Counter(x % b for x in ids).values()) != len(ids):
            return False
    return True


def support(obj, rows, u, aligned, read_only, copies, work):
    """Count distinct sectors within each request before weighting the run."""
    width, base, q = obj.matrix.width, obj.base, obj.q
    points = set()
    streams = defaultdict(Counter)
    incidence = Counter()
    for w, kind, coords, n in rows:
        units = {}
        for pt in coords:
            if pt is None:
                continue
            r, c = pt
            a = base + r * width + c
            units[a // u] = (a % q, r % q)
            if not aligned:
                points.add(a)
        if not units:
            continue
        work["request_runs"] += 1
        work["represented_requests"] += copies * n
        if aligned:
            points.update(units)
        if read_only:
            incidence[frozenset(units)] += n
        streams[w, kind][tuple(sorted(units.values()))] += n
    seen = Counter()
    for ids, count in incidence.items():
        for z in ids:
            seen[z] += count
    words = [s * u for s in sorted(points)] if aligned else sorted(points)
    repeated = sorted(s for s, n in seen.items() if n > 1)
    return words, streams, incidence, repeated


def scan(obj):
    """One stream for both position proofs. Compute Omega before admissibility.

    Only pure reads need incidence, first deletion and distinct-line costs.
    The equal-count domain is a subset of the sector-preserving domain.
    The larger domain must survive through the simultaneous minima even
    when a repeat, D or placement check would fail for one of its members.
    """
    q = obj.q
    u = obj.matrix.words_per_unit(obj.units.sector_bytes)
    b = q // u
    read_only = all(op.kind == "ld" for op in obj.warps)
    work = dict(
        block_classes=0,
        represented_blocks=0,
        request_runs=0,
        represented_requests=0,
        complete=False,
    )
    if q == u or uniform(obj, u):
        return {}, {}, dict(work, stop="position_floor")
    zero = obj.columns[0]
    equal = {i for i, c in enumerate(obj.columns) if i % q and c == zero}
    active = set(equal)
    if read_only:
        active.update(
            i
            for i, c in enumerate(obj.columns)
            if i % q and c[:2] == zero[:2] and c[2::2] == zero[2::2]
        )
    if not active:
        return {}, {}, dict(work, stop="sector_counts")
    aligned = obj.base % u == obj.matrix.width % u == 0 and all(
        i % u == 0 for i in active
    )
    work["run_elements"] = u if aligned else 1
    info = {
        i: dict(
            R=0, B=0, strict=None, repeat_split=None, largest_image=0, separation=None
        )
        for i in active
    }
    for block, copies, rows in blocks(obj, work["run_elements"]):
        if not active:
            break
        work["block_classes"] += 1
        work["represented_blocks"] += copies
        words, streams, incidence, repeated = support(
            obj, rows, u, aligned, read_only, copies, work
        )
        if not words:
            continue
        old = [x // u for x in words]
        step = [(x - obj.base) // obj.matrix.width for x in words]
        for i in sorted(active):
            fresh = [(x + r * i) // u for x, r in zip(words, step, strict=True)]
            if not aligned and not same_partition(old, fresh):
                active.remove(i)
                continue
            change = positions.position_change(streams, i, u, q)
            if change is None:
                active.remove(i)
                continue
            current = info[i]
            gain, baseline, hist = change
            if gain and current["strict"] is None:
                current["strict"] = dict(block=list(block), **gain)
            if not read_only:
                continue
            mapped = dict(zip(old, fresh, strict=True))
            if i in equal:
                # Only the least margin across blocks is needed. Taking
                # multiple copies of a block cannot change this minimum.
                upper = sum(h * n for (h, _), n in hist.items())
                lower = baseline - len(mapped)
                margin = lower - upper
                prior = current["separation"]
                if prior is None or margin < prior["margin"]:
                    current["separation"] = dict(
                        block=list(block),
                        baseline_sum=baseline,
                        different_sectors=len(mapped),
                        lower=lower,
                        upper=upper,
                        margin=margin,
                    )
            else:
                current["R"] += copies * burden(incidence, mapped, b)
            if current["repeat_split"] is None:
                witness = repeat_split(repeated, mapped, b)
                if witness:
                    current["repeat_split"] = dict(block=list(block), **witness)
            # B is exact also for degree <= 2, so there is no second pass
            # over the rows and no need to retain all per-CTA records.
            cost = bound((s // b, t // b) for s, t in mapped.items())
            current["B"] = max(current["B"], cost["B"])
            current["largest_image"] = max(
                current["largest_image"], cost["largest_image"]
            )
    else:
        work["complete"] = True

    omega, regular = {}, {}
    for i in sorted(active):
        item = info[i]
        if item["strict"] is None:
            continue
        if read_only:
            omega[i] = item
        if i not in equal:
            continue
        price = 0
        if obj.reads.has_reads and not obj.allowed(i):
            if not read_only or item["largest_image"] > 2:
                continue
            price = item["B"]
        regular[i] = dict(
            allowance_lines=price, strict=item["strict"], separation=item["separation"]
        )
    return regular, omega, work


def minimum_proofs(obj, omega):
    rep = {}
    costs = {i: (item["R"], item["B"]) for i, item in omega.items()}
    minimum, admit = joint(costs)
    rep.update(
        omega={str(i): x for i, x in omega.items()},
        minimum=list(minimum) if minimum is not None else None,
        joint=admit,
        checks={},
    )
    found = {}
    for i in admit:
        item = omega[i]
        budget = item["B"]
        for p in obj.lifts(i):
            entry = dict(
                repeat=item["repeat_split"] is None,
                D=no_worse(obj.index_score(p), obj.index_score(0)),
            )
            rep["checks"][str(p)] = entry
            if not (entry["repeat"] and entry["D"]):
                continue
            proof = positions.placement_proof(obj, p, budget)
            entry["placement"] = proof
            if proof is None:
                # This is a counterexample to the budget, not mere lack of a bound.
                results = obj.reads.resources(p)
                entry["placement_max_delta"] = {
                    n: results[n]["max_delta"] for n in ("mod", "permutation")
                }
                continue
            found[p] = dict(
                gain="position",
                method="joint_minimum",
                i=i,
                allowance_lines=budget,
                positive_request_lines=item["R"],
                strict=item["strict"],
                D=data(obj.index_score(p)),
                D_protected=True,
                placement=proof,
            )
    rep["eligible"] = sorted(found)
    return rep, found
