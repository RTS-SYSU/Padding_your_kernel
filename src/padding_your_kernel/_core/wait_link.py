"""Connect equalities of a target address map to post-run waiting evidence."""

from math import prod

from .co_wait import ceildiv, compare, direction
from .rename import relabel


def source_ranges(total, limits, high, low, first=None):
    """Projection of a two-point bounded test onto m at the lower X.

    The caller has ruled out a large enough ratio on every known
    coordinate. high and low are response endpoints, high > low >= 0.
    Input arrays here alone are in decreasing response order.
    """
    if not high > low >= 0:
        raise ValueError("unordered response endpoints")
    (minimum, u), (a, b) = limits
    if first is not None:
        minimum, a = max(minimum, first[0]), max(a, first[1])
    if minimum > u or a > b:
        return dict(excluded="first_misses_inconsistent")
    # A zero high-side count never witnesses growth. Positive over zero
    # is allowed, including when the low response upper endpoint is zero.
    top = min(b, u * low // high)
    base = max(a, total[1] - (total[0] - minimum) * low // high)
    return dict(
        target=[a, top] if u and a <= top else None,
        other=[base, b] if total[0] > minimum and base <= b else None,
    )


def necessary(order, test):
    """Same coordinates as the frozen split_L2 bounded-growth hypothesis."""
    if "higher" not in test:
        return dict(excluded="no_separation")
    v = order["values"]
    cache = order.get("cache", {})
    keys = ("J", "T", "O", "S", "Q", "D", "Q-D")
    if "target_misses" not in cache or not all(k in v for k in keys):
        return dict(excluded="no_split")
    i = test["higher"]
    high, low = test["lower_bound"], test["opposite_upper"]
    free = [k for k in keys if v[k][i] > 0 and v[k][i] * low >= v[k][1 - i] * high]
    if free:
        return dict(known_support=free)

    def side(x):
        return [x[i], x[1 - i]]

    m = side(cache["target_misses"])
    totals = side(v["M"])
    valid = source_ranges(totals, m, high, low)
    out = dict(admissible_low_m=valid, higher=i)
    # Under injective matching each target L1 miss can account for
    # at most one downstream L2 read miss. Do not assume such a path.
    if valid["target"] is not None:
        out["min_unpaired_L2_if_target"] = max(0, v["D"][1 - i] - valid["target"][1])
    if valid["other"] is not None:
        # On the other-source branch o_high > o_low, hence a lower
        # bound on m_low - m_high by conservation, including ties in M.
        out["min_target_gap_if_other"] = totals[1] - totals[0] + 1
    if "first_touch" not in cache or not order["global_requests"].get("logical_link"):
        return dict(out, first_stop="no_grouping")
    first = side([r["block_distinct"] for r in cache["first_touch"]["layouts"]])
    out["first_by_response"] = first
    unique = side([r["global_distinct"] for r in cache["first_touch"]["layouts"]])
    out["distinct_by_response"] = unique
    if valid["target"] is not None:
        out["min_first_hits_if_target"] = max(0, first[1] - valid["target"][1])
        out["min_never_missed_if_target"] = max(0, unique[1] - valid["target"][1])
    cold = source_ranges(totals, m, high, low, first)
    out["if_first_all_miss"] = cold
    if cold.get("other") is not None:
        cold["min_later_if_other"] = cold["other"][0] - first[1]
        # At least one additional other miss on the higher side. The
        # sharpest difference may be larger when the lower endpoint binds.
        o_low = totals[1] - cold["other"][1]
        o_high = max(1, ceildiv(o_low * high, low)) if low else 1
        cold["min_other_gap"] = o_high - o_low
        cold["min_later_gap"] = (
            totals[1] - totals[0] + o_high - o_low - first[1] + first[0]
        )
    return out


def consensus(ds):
    if len(set(ds)) == 1:
        return ds[0]
    if "increase" in ds and "decrease" in ds:
        return "opposite"
    return "unresolved"


def joint_fields(orders):
    series = list(orders.values())
    if len(series) != 2 or any("fields" not in r for r in series):
        return {}
    out = {}
    for k in sorted(series[0]["fields"].keys() & series[1]["fields"].keys()):
        a, b = [r["fields"][k] for r in series]

        def bounds(i):
            return [
                s["arms"][i][k] if k.startswith("fixed_") else s["arms"][i]["device"][k]
                for s in series
            ]

        left, right = bounds(0), bounds(1)
        outer = [
            min(v[0] for v in right) - max(v[1] for v in left),
            max(v[1] for v in right) - min(v[0] for v in left),
        ]
        out[k] = dict(
            by_order=[a["delta"], b["delta"]],
            direction=consensus([a["direction"], b["direction"]]),
            per_issue=consensus([a["per_issue_sign"], b["per_issue_sign"]]),
            all_cross=outer,
            all_cross_direction=direction(outer),
        )
    return out


def attach(cfg, pads, sector, line, orders, joint_ok):
    """Only qualified order-local pairs, stored in reference/candidate order."""
    blocks = prod(cfg["grid"])
    w = blocks * ceildiv(prod(cfg["block"]), 32)
    geometry = relabel(cfg, pads, sector, line)
    findings = {}
    for key, order in orders.items():
        if "excluded" in order:
            findings[key] = dict(excluded=order["excluded"])
            continue
        cols = order["values"]
        pair = [{k: seq[i] for k, seq in cols.items()} for i in (0, 1)]
        linked = order["global_requests"].get("correspondence") == "static_checked"
        row = compare(pair, w, blocks)
        if "quantities" in row:
            row["source"] = necessary(order, row["quantities"])
        row["static"] = linked
        findings[key] = row
    agreed = joint_fields(findings) if joint_ok else {}
    return dict(
        pads=list(pads),
        launch_warps=w,
        geometry=geometry,
        orders=findings,
        joint=agreed,
        static_joint=joint_ok
        and len(findings) == 2
        and all(x.get("static") for x in findings.values()),
        changes_selection=False,
    )


def analyze(selection, data):
    return attach(
        selection["access_input"],
        [0, selection["pad"]],
        selection["sector_bytes"],
        selection["line_bytes"],
        data["orders"],
        "excluded" not in data["joint"],
    )
