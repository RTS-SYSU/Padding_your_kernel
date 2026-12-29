"""Compare an already selected layout to an independent instruction projection.

For an observed pair of sector totals, the least possible variation of
positive request weights is a two-coordinate problem. A weight multiplies
the same request in BOTH layouts. There is no fit to time, latency or a
device-specific cost. No function in the selector imports this module.
"""

from fractions import Fraction

from ._core.access_input import parse_description, require
from ._core.parametric import _integer
from ._core.scalar_maps import grouped
from .instructions import transitions, _SECTOR
from .pair_labels import extra_lower_bound, paired_labels, sector_pairs


def _total(counts, weights=None):
    return tuple(
        sum(k[j] * n * (weights[k] if weights else 1) for k, n in counts.items())
        for j in (0, 1)
    )


def _cone(points, pair):
    """Nonnegative real cone of strictly positive vectors in two dimensions."""
    if pair == (0, 0):
        return True
    u, v = pair
    if min(u, v) <= 0 or not points:
        return False
    crosses = [a * v - b * u for a, b in points]
    return min(crosses) <= 0 <= max(crosses)


def required_spread(counts, issued):
    """Sharp *real* lower bound, and a constructive witness if one exists.

    Equal request pairs can be averaged without increasing their range.
    For d_i=det(x_i,issued), let P,N be positive and negative determinant
    mass. The weighted total is parallel to issued iff the masses balance.
    The least max/min weight ratio is max(P,N)/min(P,N); set all requests
    on the deficient side to this factor, then rescale once. Zero determinant
    mass on both sides needs only a uniform factor. Exactly one empty side
    precludes strictly positive weights.
    """
    require(
        isinstance(counts, dict)
        and counts
        and all(
            isinstance(k, tuple)
            and len(k) == 2
            and all(_integer(x, 1) for x in k)
            and _integer(n, 1)
            for k, n in counts.items()
        ),
        "invalid request histogram",
    )
    require(
        isinstance(issued, (tuple, list))
        and len(issued) == 2
        and all(_integer(v) for v in issued),
        "invalid issued totals",
    )
    u, v = issued
    old = _total(counts)
    residual = (u - old[0], v - old[1])
    det = {k: k[0] * v - k[1] * u for k in counts}
    plus = sum(n * max(det[k], 0) for k, n in counts.items())
    minus = sum(n * max(-det[k], 0) for k, n in counts.items())
    hist = [[*k, counts[k]] for k in sorted(counts)]
    result = dict(
        histogram=hist,
        determinants=[plus, minus],
        nonnegative_relaxation=_cone(counts, (u, v)),
        additional_copies_relaxation=_cone(counts, residual),
        minimum_ratio=None,
        weights=None,
    )
    if result["additional_copies_relaxation"]:
        result["extra_requests"] = extra_lower_bound(counts, residual)
    if not min(u, v) or bool(plus) != bool(minus):
        return result
    weights = {
        k: (minus if det[k] > 0 else plus if det[k] < 0 else min(plus, minus)) or 1
        for k in counts
    }
    scale = Fraction(u, _total(counts, weights)[0])
    w = {k: a * scale for k, a in weights.items()}
    radius = max(w.values()) / min(w.values())
    if _total(counts, w) != (u, v) or radius != (
        Fraction(max(plus, minus), min(plus, minus)) if plus else 1
    ):
        raise ArithmeticError("invalid positive repetition witness")
    result.update(
        minimum_ratio=str(radius), weights=[str(w[k]) for k in sorted(counts)]
    )
    return result


def _histograms(config, pad):
    """Rebuild both layouts from the same physical warp, never two marginal histograms."""
    data = {
        k: config[k]
        for k in ("matrix", "accesses", "grid", "block", "domain")
        if k in config
    }
    launch, matrix = parse_description(grouped(data))
    return transitions(launch, matrix, pad)


def _comparison(logical, issued, load):
    """The uniform cases have closed-form answers even without a histogram."""
    row = dict(
        logical=list(logical),
        issued=list(issued),
        same_delta=logical[1] - logical[0] == issued[1] - issued[0],
        same_totals=logical == issued,
        uniform_factor=None,
        minimum_ratio=None,
        additional_copies_relaxation=None,
    )
    if not any(logical):
        row["status"] = "absent" if not any(issued) else "unexpected_direction"
        return row
    if min(logical) <= 0:
        raise ArithmeticError("logical request disappeared under padding")
    if logical[0] * issued[1] == logical[1] * issued[0]:
        ratio = Fraction(issued[0], logical[0])
        row.update(
            status="same"
            if ratio == 1
            else "uniform_possible"
            if ratio
            else "all_omitted",
            uniform_factor=str(ratio),
            minimum_ratio="1" if ratio else None,
            additional_copies_relaxation=ratio >= 1,
        )
        return row
    counts = load()
    if _total(counts) != logical:
        raise ArithmeticError("sector histogram and logical projection disagree")
    info = required_spread(counts, issued)
    return dict(
        row,
        status="nonuniform_required"
        if info["minimum_ratio"]
        else "no_positive_weights",
        **info,
    )


def _launch(config, identity, shape, fold_grid_z):
    m = config["matrix"]
    if not shape or list(shape) != [m["rows"], m["width"]]:
        return "target_shape_unverified"
    gx, gy, *gz = identity["grid"]
    bx, by, *bz = identity["block"]
    if bz not in ([], [1]) or list(config["block"]) != [bx, by]:
        return "block_mismatch"
    if gz not in ([], [1]) and not fold_grid_z:
        return "grid_folding_undeclared"
    if list(config["grid"]) != [gx, gy * (gz[0] if gz else 1)]:
        return "grid_mismatch"
    return None


def compare(selection, diagnosis, *, shape, fold_grid_z=False):
    """Apply the two-layout bound to declared target read and write totals.

    A projection is external evidence. Algebra on its values can still be
    checked after a restored capture, but this never qualifies that capture.
    The header identifies the operand. A matrix label in the anonymous input
    is not an identifier, and the caller must assert that it is that operand.
    """
    config = selection["access_input"]
    identity = diagnosis["identity"]
    pad = selection["pad"]
    out = dict(
        pad=pad,
        target=identity["target"],
        orders={},
        scope="conditional_on_target_mapping_and_declared_grouping",
        grid_folding="by+grid_y*bz" if fold_grid_z else None,
        shape=shape,
        sector_bytes=_SECTOR,
    )
    if not pad or identity["pad"] != pad:
        return dict(out, excluded="different_layout_decision")
    if selection["sector_bytes"] != _SECTOR:
        return dict(out, excluded="different_sector_unit")
    failure = _launch(config, identity, shape, fold_grid_z)
    if failure:
        return dict(out, excluded=failure)
    m = config["matrix"]
    size = m.get("element_bytes", 4)
    base = m.get("base", 0)
    comparison_cache = {}
    histograms = None

    def histogram(direction):
        nonlocal histograms
        if histograms is None:
            histograms = _histograms(config, pad)
        return histograms[direction]

    first, last = selection["fixed_geometry"]
    if first["pad"] != 0 or last["pad"] != pad:
        raise ArithmeticError("different layout pair")
    out["V_ratio"] = selection["access_proof"]["V"]["ratio"]
    out["V_mask_ratio"] = selection["access_proof"]["V"]["mask_ratio"]
    for mode, row in diagnosis["orders"].items():
        actual = (row.get("bases") or {}).get(identity["target"])
        item = out["orders"][mode] = dict(
            capture_exclusion=row.get("excluded"),
            sector_phase=base % _SECTOR,
            observed_sector_phase=actual % _SECTOR if actual is not None else None,
        )
        sizes = (
            row.get("reconstruction", {})
            .get("operands", {})
            .get(identity["target"], {})
        )
        item["element_bytes"] = size
        item["instruction_element_bytes"] = sizes.get("element_bytes")
        if item["instruction_element_bytes"] not in (None, size):
            item["excluded"] = "element_size_mismatch"
            continue
        if actual is None or actual % _SECTOR != base % _SECTOR:
            item["excluded"] = "sector_phase_unverified"
            continue
        if actual % size or actual + m["rows"] * (m["width"] + pad) * size > 2**64:
            item["excluded"] = "physical_target_incompatible"
            continue
        projection = row.get("projection")
        if projection is None:
            item["excluded"] = "missing_issued_projection"
            continue
        values = [projection["issued"][key] for key in ("0", str(pad))]
        totals = bool(
            all(
                row["counters"][label] == [v[j] + v[j + 1] for v in values]
                for j, label in ((0, "global_read"), (2, "global_write"))
            )
        )
        item.update(
            whole_totals_match=totals, qualified=totals and not row.get("excluded")
        )
        for i, kind in enumerate(("ld", "st")):
            logical = (first["six"][i], last["six"][i])
            issued = tuple(v[2 * i] for v in values)
            key = kind, issued
            if key not in comparison_cache:
                comparison_cache[key] = _comparison(
                    logical, issued, lambda: sector_pairs(histogram(kind))
                )
            item[kind] = comparison_cache[key].copy()
            entries = projection.get("transitions", {}).get(kind)
            if entries:
                if selection["line_bytes"] != 128 or base % 128 != actual % 128:
                    item[kind]["labels_excluded"] = "line_phase_or_unit_unverified"
                else:
                    observed = paired_labels(histogram(kind), entries)
                    if observed["lines"][0] != [
                        first["six"][4 + i],
                        last["six"][4 + i],
                    ]:
                        raise ArithmeticError("line totals disagree")
                    item[kind]["paired_labels"] = observed
    return out
