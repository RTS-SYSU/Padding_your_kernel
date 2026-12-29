"""Post-run comparisons. All pairs use [pad0, selected] even in reverse order."""

from ._core.bounds import _integer, _difference
from ._core.response import extra_hits, first_box, models, whole_models


def common_sign(changes):
    """Strict signs only. Zero, disagreement and absence carry no direction."""
    values = tuple(changes)
    if values and all(x > 0 for x in values):
        return 1
    if values and all(x < 0 for x in values):
        return -1
    return 0


def wait_evidence(cells, direction, *, excluded=None):
    """Use integer cross-products for the two normalized comparisons."""
    data = dict(support=False, strict_support=False)
    if excluded:
        data["excluded"] = excluded
    if len(cells) != 2:
        raise ValueError("expected two layouts in baseline, selected order")
    for c in cells:
        a, j, w, waiting = (c.get(k) for k in ("active", "issue", "warps", "waiting"))
        if (not all(_integer(v) for v in (a, j, waiting)) or not 0 < j <= a or
                (w is not None and (not _integer(w) or a > w or w - waiting < j))):
            return dict(data, excluded=excluded or "invalid_execution_totals")
    j, k = (c["issue"] for c in cells)
    e, f = (c["active"]-c["issue"] for c in cells)
    waiting, m = (c["waiting"] for c in cells)
    # The last two entries are numerators over the same positive denominator.
    changes = [f-e, m-waiting, f*j-e*k, m*j-waiting*k]
    sign = common_sign(changes)
    elapsed = {"slower": 1, "faster": -1}.get(direction, 0)
    support = not excluded and sign == elapsed != 0
    return dict(data, E=[e, f], L=[waiting, m], J=[j, k], changes=changes,
                denominator=j*k, sign=sign, equal_issue=j == k, support=support,
                strict_support=support and j == k)


def read_box(total, target, misses):
    """Count-only interval, conditional on correct target read coverage."""
    if (not all(_integer(v) for v in (total, target, misses)) or
            max(target, misses) > total):
        raise ValueError("incompatible read counts")
    return [max(0, misses-(total-target)), min(target, misses)]


def issued_evidence(cells, issued, *, first=None, excluded=None):
    """Check a separate, instruction-level reconstruction against absolute totals.

    issued gives (target_read, other_read, target_write, other_write) for each
    layout. Optional first gives (F_target, F_other, shared_initial_hits) with
    disjoint sectors. The caller establishes the instruction and supply premises.
    No residual is silently treated as an independently verified other source.
    """
    if len(cells) != 2 or len(issued) != 2 or (first is not None and len(first) != 2):
        raise ValueError("expected two layouts")
    boxes, matched = [], []
    for i, (c, counts) in enumerate(zip(cells, issued, strict=True)):
        t, o, w, v = counts
        if not all(_integer(x) for x in counts):
            raise ValueError("invalid issued count")
        g, s = c.get("global_read"), c.get("global_write")
        matched.append(dict(read=_integer(g) and t+o == g, write=_integer(s) and w+v == s))
    out = dict(matched=matched)
    if excluded or not all(all(x.values()) for x in matched):
        return dict(out, excluded=excluded or "issued_totals_mismatch")
    if not all(x[0] for x in issued):
        return dict(out, excluded="no_target_read")
    for i, (c, (t, o, _, _)) in enumerate(zip(cells, issued, strict=True)):
        m = c.get("l1_miss")
        if not _integer(m) or m > t+o:
            return dict(out, excluded="incompatible_or_missing_read_counts")
        low, high = read_box(t+o, t, m)
        boxes.append([low, high])
        if first is not None:
            a, b, k = first[i]
            if not all(_integer(x) for x in (a, b, k)) or a > t or b > o:
                raise ValueError("invalid first-access bounds")
    out.update(count_box=boxes, count_delta=_difference(*boxes))
    if first is not None:
        conditional = first_box(boxes, [c["l1_miss"] for c in cells], first)
        if conditional is None:
            out["conditional_excluded"] = "inconsistent_first_access_assumptions"
        else:
            out.update(conditional_box=conditional, conditional_delta=_difference(*conditional))
    return out


def order_contrast(forward, reverse):
    """Compare layout and capture order separately using canonical layout pairs."""
    out = {}
    for key in ("l2_read", "l2_miss", "dram_read", "dram_write"):
        a, b, c, d = (cell.get(key) for cell in (*forward, *reverse))
        if all(_integer(n) for n in (a, b, c, d)):
            out[key] = dict(layout_delta=[b-a, d-c], later_minus_first=[c-a, b-d],
                            opposite=(b-a)*(d-c) < 0, direction=common_sign([b-a, d-c]))
    return out


def analyze_order(cells, direction="unresolved", *, issued=None, first=None, excluded=None):
    """Diagnose a verified same-work counter pair, indexed as [pad0, candidate].

    The collector or offline importer checks capture identity and layout order.
    Explicit pass and restoration counts are mandatory here. Issued projections
    are separate evidence. Their source and first-hit assumptions remain
    conditional even when every projected count matches.
    """
    if len(cells) != 2 or any(not isinstance(c,dict) for c in cells):
        raise ValueError("expected two counter cells")
    if first is not None and issued is None:
        raise ValueError("first-access conditions require an issued projection")
    if not excluded:
        if any(not _integer(c.get("passes")) or c["passes"] != 1 for c in cells):
            excluded = "single_pass_unverified"
        elif any(not _integer(c.get("restores")) for c in cells):
            excluded = "cta_restoration_unverified"
        elif any(c["restores"] for c in cells):
            excluded = "cta_restored"
    wait = wait_evidence(cells,direction,excluded=excluded)
    account = (issued_evidence(cells,issued,first=first,excluded=excluded)
               if issued is not None else dict(excluded=excluded or "missing_issued_projection"))
    out = dict(wait=wait,issued=account,
               interpretation="compatibility_is_not_causation")
    stop = excluded or wait.get("excluded")
    if stop:
        return dict(out,excluded=stop)
    columns = {key:[c.get(k) for c in cells]
               for key,k in (("G","global_read"),("W","global_write"),("M","l1_miss"))}
    if not all(_integer(n) for pair in columns.values() for n in pair) or any(
        m>g for m,g in zip(columns["M"],columns["G"],strict=True)
    ):
        return dict(out, excluded="incompatible_or_missing_read_write_counts")
    outcomes = {k:wait[k] for k in ("E","L")}
    total = dict(J=wait["J"], G=columns["G"], W=columns["W"])
    misses = columns["M"]
    out["whole"] = whole_models(total,outcomes,misses)
    out["observations"] = dict(**columns,**outcomes,J=wait["J"])
    if "excluded" in account:
        return dict(out,source_excluded=account["excluded"])
    base = dict(J=wait["J"], T=[x[0] for x in issued], O=[x[1] for x in issued], W=columns["W"])
    out["observations"].update(T=base["T"],O=base["O"])
    out["read_class"] = "mixed" if any(base["O"]) else "target"
    out["count"] = models(base,outcomes,misses,account["count_box"])
    if first is not None:
        if "conditional_box" in account:
            out["first"] = models(base,outcomes,misses,account["conditional_box"])
        else:
            out["first_excluded"] = account["conditional_excluded"]
        out["minimum_extra_first_hits"] = {
            name:extra_hits(base,outcomes,misses,account["count_box"],first,name)
            for name in out["count"]
        }
    return out


def order_envelope(forward, reverse, *, equal_bases):
    """Exact two-order identified sets under shared-direction slot drift.

    Call after validating both same-work, same-image captures. f and r are
    layout differences, each candidate minus baseline. If f = d + u and
    r = d - v with u*v >= 0, then (f-d)(d-r) >= 0, and conversely. The
    closed interval is sharp even when the magnitudes of u and v differ.
    Without this explicit assumption, only differences are observations.
    """
    from fractions import Fraction

    def pair(value):
        return [value.numerator, value.denominator]

    def quantities(c):
        out = {dst: Fraction(c[src]) for dst,src in (
            ("G","global_read"), ("W","global_write"), ("M","l1_miss"),
            ("J","issue"), ("L","waiting"), ("l2_read","l2_read"), ("l2_miss","l2_miss"),
            ("dram_read","dram_read"), ("dram_write","dram_write")) if _integer(c.get(src))}
        if out.get("J") and _integer(c.get("active")) and c["active"] >= c["issue"]:
            out["E"] = c["active"]-out["J"]
            out["E/J"] = out["E"]/out["J"]
            if "L" in out:
                out["L/J"] = out["L"]/out["J"]
        return out

    if len(forward)!=2 or len(reverse)!=2:
        raise ValueError("expected two paired orders")
    a,b,c,d = map(quantities, (*forward,*reverse))
    results = {}
    for key in sorted(a.keys() & b.keys() & c.keys() & d.keys()):
        x,y = b[key]-a[key], d[key]-c[key]
        item = dict(forward=pair(x),reverse=pair(y),opposite=x*y<0,sign=common_sign((x,y)))
        if equal_bases is True:
            item["conditional_interval"] = [pair(min(x,y)),pair(max(x,y))]
        results[key] = item
    result = dict(deltas=results,opposite=[k for k,v in results.items() if v["opposite"]],
                  encoding="signed_numerator_positive_denominator")
    if equal_bases is True:
        result["assumption"]="stable_layout_difference_and_same_sign_slot_drift_within_metric"
    else:
        result["excluded"]="absolute_addresses_differ_or_unknown"
    return result
