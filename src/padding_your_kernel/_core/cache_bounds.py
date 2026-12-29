"""L1 load-sector attribution for one qualified profile order.

All pairs use baseline, candidate order. Deltas are candidate minus baseline.
Hardware assumptions are explicit and never change the measured intervals.
"""
from .bounds import _difference, _integer


def _counts(values, name):
    if not (isinstance(values, (list, tuple)) and len(values) == 2
            and all(_integer(x) for x in values)):
        raise ValueError(f"{name} must contain two nonnegative integer counts")
    return list(values)


def _inputs(misses, reads):
    """First here means first in a warp, even for data shared between warps."""
    if not isinstance(misses, (list, tuple)) or len(misses) != 2:
        raise ValueError("expected two target miss intervals")
    target, first, repeat = [], [], []
    for side, bounds in zip(("baseline", "candidate"), misses):
        lo, hi = (bounds, bounds) if _integer(bounds) else _counts(bounds, "target misses")
        total, r = reads[side]["touches"], reads[side]["within_warp"]
        if not (_integer(total) and _integer(r) and r <= total and lo <= hi <= total):
            raise ValueError("invalid repeat or miss count")
        target.append([lo, hi])
        first.append(total - r)
        repeat.append(r)
    return target, first, repeat


def _project(target, first, repeat, first_min=(0, 0), repeat_min=(0, 0), delta_cap=None):
    """Project m = f + r, with optional m_candidate - m_baseline <= delta_cap.

    The two per-layout intervals alone lose correlation if a bound couples
    layouts. Eliminate the other component too, e.g. dr <= delta_cap - min(df).
    """
    m, f, r = [], [], []
    for i, (lo, hi) in enumerate(target):
        lo = max(lo, first_min[i] + repeat_min[i])
        if first_min[i] > first[i] or repeat_min[i] > repeat[i] or lo > hi:
            return None
        m.append([lo, hi])
    if delta_cap is not None:
        if m[1][0] - m[0][1] > delta_cap:
            return None
        m[0][0] = max(m[0][0], m[1][0] - delta_cap)
        m[1][1] = min(m[1][1], m[0][1] + delta_cap)
    for i, (lo, hi) in enumerate(m):
        f.append([max(first_min[i], lo - repeat[i]), min(first[i], hi - repeat_min[i])])
        r.append([max(repeat_min[i], lo - first[i]), min(repeat[i], hi - first_min[i])])
    dm, df, dr = _difference(*m), _difference(*f), _difference(*r)
    if delta_cap is not None:
        dm[1] = min(dm[1], delta_cap)
        df[1] = min(df[1], delta_cap - dr[0])
        dr[1] = min(dr[1], delta_cap - df[0])
    # A layout change can create or remove repeat requests. The count of
    # repeat hits is the remaining part of this (possibly changed) population.
    change = repeat[1] - repeat[0]
    return dict(target_misses=m, target_delta=dm, first_misses=f, first_delta=df,
                repeat_misses=r, repeat_delta=dr, repeat_count_delta=change,
                repeat_hit_delta=[change-dr[1], change-dr[0]])


def count_partition(misses, reads):
    """Bounds for traffic reports using only target misses and 32 B read counts."""
    result = _project(*_inputs(misses, reads))
    return {k: result[k] for k in ("first_misses", "repeat_misses", "first_delta", "repeat_delta")}


def _project_scopes(reads, target, first, repeat, first_min=(0,0),
                    repeat_min=(0,0), delta_cap=None):
    """Project the same constraints at the warp and CTA service boundaries.

    Per sector, its first service in the grid is a CTA first and a warp first.
    Every repeat in a warp is also a repeat in its CTA. Thus the initial
    supply minimum (on grid firsts) and the retention minimum (on warp
    repeats) survive the change of partition. Marginal bounds cannot be added.
    """
    result = _project(target, first, repeat, first_min, repeat_min, delta_cap)
    if result is None:
        return None
    peers = [reads[s].get("across_warps_in_block") for s in ("baseline","candidate")]
    if peers == [None,None]:
        return result
    if any(not _integer(n) or n > w for n,w in zip(peers,first)):
        raise ValueError("invalid counts of CTA-shared reads")
    block = [w-n for w,n in zip(first,peers)]
    again = [r+n for r,n in zip(repeat,peers)]
    cta = _project(target, block, again, first_min, repeat_min, delta_cap)
    if cta is None:
        return None
    cta["first_hits"] = [[b-hi,b-lo] for b,(lo,hi) in zip(block,cta["first_misses"])]
    result["cta"] = {k:v for k,v in cta.items() if not k.startswith("target_")}
    return result


def broadcast_min(domains, lines, sectors_per_line, *, common_domains=None, exceptions=0):
    """Conditional lower bound on baseline auxiliary hits plus candidate misses.

    Every candidate domain reads all specified read-only sectors after the
    baseline. Each first demand either misses or inherits valid data under a
    continuously resident tag from a baseline read in the same domain. From
    that read onward its warp reads every later sector in a common order,
    repeating each after completion while the valid tag preserves the fill.
    Thus k inherited sectors witness at least k - 1 baseline hits if k > 0.
    Unknown overlap allows full overlap. Deduct one exception per uncovered
    first demand or lost hit witness. The caller must verify these conditions.
    """
    if common_domains is None:
        common_domains = domains
    if not (_integer(domains, 1) and _integer(lines) and _integer(sectors_per_line, 1)
            and sectors_per_line <= 4 and _integer(common_domains)
            and common_domains <= domains and _integer(exceptions)):
        raise ValueError("invalid broadcast domain, line or exception count")
    return max(0, lines * (domains * sectors_per_line - common_domains) - exceptions)


def _auxiliary(order, reads, counts):
    """An upper bound on auxiliary reads alone does not give an exact offset."""
    requests = order.get("requests", {})
    if not requests.get("matched"):
        return None
    totals = requests.get("counts", {})
    sides = ("baseline", "compared")
    if not all("ld" in totals.get(s, {}) for s in sides):
        return None
    auxiliary, misses = [], []
    for i, (s, k) in enumerate(zip(sides, ("baseline", "candidate"))):
        entry = totals[s]["ld"]
        total, miss = entry.get("observed"), order["cache"][s]["l1_miss"]
        predicted = entry.get("predicted")
        if not (_integer(total) and _integer(predicted) and total == predicted and _integer(miss)):
            raise ValueError("invalid global load counts")
        other = total - reads[k]["touches"]
        lo, hi = counts["target_misses"][i]
        if other < 0 or lo < miss - other or hi > miss:
            raise ValueError("target misses disagree with global load counts")
        auxiliary.append(other)
        misses.append(miss)
    # dm = offset - (baseline auxiliary hits + candidate auxiliary misses).
    offset = misses[1] - misses[0] + auxiliary[0]
    lo, hi = counts["target_delta"]
    return dict(reads=auxiliary, offset=offset, threshold=max(0, offset + 1),
                possible=[offset - hi, offset - lo])


def _supply(supply):
    if not isinstance(supply, dict) or set(supply) != {"domains", "capacity_bytes", "extra_first_hits"}:
        raise ValueError("supply requires domains, capacity_bytes and extra_first_hits")
    domains, capacity = supply["domains"], supply["capacity_bytes"]
    if not _integer(domains, 1) or not _integer(capacity):
        raise ValueError("invalid domain count or initial capacity")
    return dict(domains=domains, capacity_bytes=capacity,
                extra_first_hits=_counts(supply["extra_first_hits"], "extra_first_hits"))


def attribution(order, flows, *, supply=None, auxiliary_min=None, cut_lower=None):
    """Project one validated observations order against its matching geometry.

    supply bounds distinct initial 32 B sectors across at most 'domains' caches
    of 'capacity_bytes' each. The caller bounds additional first hits per side,
    including aliasing, stores, prefetches and other supply outside that budget.
    One first service per distinct target sector is subject to this budget.
    All other warp-first services of a shared sector may hit for free.

    cut_lower certifies per-side lower bounds on within-warp repeat misses.
    auxiliary_min certifies a lower bound on baseline auxiliary hits plus
    candidate auxiliary misses, for this order alone. No bound is implied by
    a measured decrease. All supplied constraints must hold simultaneously.
    """
    assumptions = {}
    if supply is not None:
        assumptions["supply"] = _supply(supply)
    if cut_lower is not None:
        assumptions["cut_lower"] = _counts(cut_lower, "cut_lower")
    if auxiliary_min is not None:
        if not _integer(auxiliary_min):
            raise ValueError("auxiliary_min must be a nonnegative integer")
        assumptions["auxiliary_min"] = auxiliary_min

    cache = order["cache"]
    result = dict(order=order["order"])
    if not cache["qualified"]:
        return dict(result, excluded=cache.get("reasons") or ["cache_excluded"])
    if "ld" not in flows:
        return dict(result, excluded=["no_target_read"])
    if "target_l1_miss" not in cache["delta"]:
        return dict(result, excluded=["missing_target_bound"])
    reads = flows["ld"]["32"]
    misses = [cache[s]["target_l1_miss"] for s in ("baseline", "compared")]
    target, first, repeat = _inputs(misses, reads)
    counts = _project_scopes(reads, target, first, repeat)
    if counts["target_delta"] != list(cache["delta"]["target_l1_miss"]):
        raise ValueError("inconsistent target miss delta")
    result["counts"] = counts
    auxiliary = _auxiliary(order, reads, counts)
    if auxiliary is not None:
        result["auxiliary"] = auxiliary
    if not assumptions:
        return result

    conditional = result["conditional"] = dict(assumptions=assumptions)
    first_min = [0, 0]
    if supply is not None:
        unique = [reads[s].get("unique") for s in ("baseline", "candidate")]
        blocks = [w-reads[s].get("across_warps_in_block",0)
                  for s,w in zip(("baseline","candidate"),first)]
        if any(not _integer(u) or u > b or (not u and w)
               for u,b,w in zip(unique,blocks,first)):
            conditional.update(status="unsupported", reason="invalid_sector_union")
            return result
        # W-F warp-first requests are not global first services. Their hits
        # do not require an initial copy. The other F first services do.
        shared = [w-u for w,u in zip(first,unique)]
        budget = assumptions["supply"]
        initial = budget["domains"] * (budget["capacity_bytes"] // 32)
        cap = [min(w, h + initial + e)
               for w,h,e in zip(first, shared, budget["extra_first_hits"])]
        conditional["first_hit_cap"] = cap
        conditional["shared_first_allowance"] = shared
        first_min = [f - h for f, h in zip(first, cap)]
    delta_cap = None
    if auxiliary_min is not None:
        if auxiliary is None:
            conditional.update(status="unsupported", reason="incomplete_load_partition")
            return result
        delta_cap = auxiliary["offset"] - auxiliary_min
    projection = _project_scopes(reads, target, first, repeat, first_min,
                                 assumptions.get("cut_lower", (0, 0)), delta_cap)
    if projection is None:
        conditional.update(status="incompatible", reason="empty_intersection")
    else:
        conditional.update(status="ok", **projection)
    return result


def locations(projection, placement):
    """Partition repeat positions by one side's geometry at a time.

    Only the endpoint capacity of the side losing misses can pay for a
    decrease. Different partitions may overlap. Never add their residuals.
    """
    sides = ("baseline", "candidate")
    result = {}
    scopes = (("group","position_upper"), ("block","block_position_upper"))
    if placement["mapping"] is not None:
        for label,field in scopes:
            result["outside_"+label+"_min"] = [
                [max(0, pair[0] - u) for u in placement[s][field]]
                for s,pair in zip(sides, projection["repeat_misses"])]
        if "cta" in projection:
            result["outside_cta_min"] = [
                [max(0,pair[0]-u) for u in placement[s]["cta_position_upper"]]
                for s,pair in zip(sides,projection["cta"]["repeat_misses"])]
    lo, hi = projection["repeat_delta"]
    common = placement["common_repeats"]
    if common:
        # The complement can account for at most R_i - common misses.
        other = [placement[s]["repeat_positions"]-common for s in sides]
        a,b = [[max(0,x-u),min(common,y)] for (x,y),u in zip(
               projection["repeat_misses"],other)]
        result["common_repeat_misses"] = [a,b]
        result["common_repeat_delta"] = [max(b[0]-a[1],lo-other[1]),
                                         min(b[1]-a[0],hi+other[0])]
    if lo <= 0 <= hi:
        return result
    decrease = hi < 0
    needed = -hi if decrease else lo
    side = "baseline" if decrease else "candidate"
    window = "smaller" if decrease else "larger"
    result.update(direction="fewer" if decrease else "more", required=needed)
    if "window_repeat_capacity" in placement:
        result.update(window=window, outside_window_min=max(
            0, needed - placement["window_repeat_capacity"][window]))
    if placement["mapping"] is not None:
        result["group_side"] = side
        for label,field in scopes:
            result["net_outside_"+label+"_min"] = [max(0, needed - u) for u in placement[side][field]]
    return result
