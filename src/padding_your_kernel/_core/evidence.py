"""Traceable post-run analysis for one anonymous, preselected layout.

Identity checks are exact. Hardware inputs are supplied with explicit provenance.
A hash binds a declaration. It cannot prove the declaration true.
"""

from fractions import Fraction as F
from math import isfinite
from statistics import median
import re

from .api import digest
from . import decision, links, power
from .access_input import fields, require
from .counts.links import bounds
from .counts.peaks import interval
from .counts.timing_bounds import sensitivity
from .margins import POINTS, analyze, necessary_increments, pair
from .reach import labels, requirements, joint_requirements


def _int(x, minimum=0):
    return type(x) is int and x >= minimum


def _hash(x):
    return isinstance(x, str) and re.fullmatch("[0-9a-f]{64}", x) is not None


def _sign(x):
    return (x > 0) - (x < 0)


def _common(xs):
    return 1 if xs and min(xs) > 0 else -1 if xs and max(xs) < 0 else 0


def _delta(x):
    return x[1] - x[0]


def _difference(x):
    return [x[1][0] - x[0][1], x[1][1] - x[0][0]]


def _identity(selection, record, row):
    require(
        row.get("device") == record["device"]
        and row.get("binary_sha256") == record["binary_sha256"],
        "binary or device mismatch",
    )
    require(_hash(row.get("data_sha256")), "missing logical data digest")
    if "input_sha256" in row:
        require(
            row["input_sha256"] == selection["input_sha256"], "capture input mismatch"
        )
    if "sector_bytes" in row:
        require(
            _int(row["sector_bytes"], 1)
            and row["sector_bytes"] == selection["sector_bytes"],
            "capture unit mismatch",
        )
    bases = row.get("bases")
    target = record["target"]
    require(
        isinstance(bases, dict)
        and target in bases
        and all(
            isinstance(k, str) and k and _int(v, 1) and v < 2**64
            for k, v in bases.items()
        ),
        "missing operand addresses",
    )
    m = selection["access_input"]["matrix"]
    origin = m.get("base", 0)
    if isinstance(origin, str):
        origin = int(origin, 16 if origin.lower().startswith("0x") else 10)
    require(
        (bases[target] - origin) % selection["line_bytes"] == 0,
        "target address phase differs from the selected configuration",
    )
    require(
        bases[target]
        + m["rows"] * selection["pitch_elements"] * m.get("element_bytes", 4)
        <= 2**64,
        "target range exceeds address space",
    )


def _timing(selection, record):
    rows = record.get("timing", [])
    require(isinstance(rows, list), "invalid timing records")
    if not rows:
        return dict(direction="unresolved", excluded="no_paired_timing")
    pad = selection["pad"]
    require(len(rows) == 3, "expected three independent process records")
    groups, seeds = [], set()
    for row in rows:
        require(isinstance(row, dict), "invalid process record")
        _identity(selection, record, row)
        if "pad" in row:
            require(_int(row["pad"], 1) and row["pad"] == pad, "timing pad mismatch")
        seed = row.get("seed")
        require(
            _int(seed) and seed not in seeds and _int(row.get("checks"), 1),
            "unique seeds and verified outputs required",
        )
        seeds.add(seed)
        events = row.get("events")
        require(
            isinstance(events, list)
            and len(events) == 8
            and all(isinstance(e, dict) for e in events),
            "expected eight rounds",
        )
        require(
            all(
                sum(e.get("order") == seq for e in events) == 4
                for seq in ([0, pad], [pad, 0])
            ),
            "unbalanced order",
        )
        group = []
        for event in events:
            raw = event.get("us")
            require(
                isinstance(raw, dict)
                and raw.keys() == {"0", str(pad)}
                and isinstance(event["order"], list)
                and all(_int(i) for i in event["order"]),
                "incorrect pair identity",
            )
            arms = []
            for label in ("0", str(pad)):
                x = raw[label]
                require(
                    isinstance(x, list)
                    and len(x) == 3
                    and all(
                        type(t) in (int, float) and t > 0 and isfinite(t) for t in x
                    ),
                    "expected positive microsecond triplets",
                )
                arms.append(median(F(t) for t in x))
            group.append(arms)
        groups.append(group)
    savings = [median(1 - b / a for a, b in group) for group in groups]
    ratio = [b / a for group in groups for a, b in group]
    sign = _common(savings)
    direction = {1: "faster", -1: "slower", 0: "unresolved"}[sign]
    return dict(
        direction=direction,
        rounds=len(ratio),
        process_fractions=list(map(pair, savings)),
        saved_pct=float(100 * median(1 - z for z in ratio)),
        speedup=float(median(1 / z for z in ratio)),
        process_saved_pct=[float(100 * s) for s in savings],
        sensitivity=sensitivity(pad, rows, direction),
        records_sha256=digest(rows),
    )


def _projection(points, v, logical):
    if not {"G", "S"} <= v.keys():
        return dict(excluded="missing_global_counts")
    if not all("projection" in p for p in points):
        return dict(excluded="no_independent_projection")
    src = [p["projection"] for p in points]
    keys = ("T", "O", "TW", "OW")
    for x in src:
        fields(x, (*keys, "grouping_verified", "source_sha256"))
        require(
            _hash(x["source_sha256"])
            and type(x["grouping_verified"]) is bool
            and all(_int(x[k]) for k in keys),
            "invalid source projection",
        )
    result = dict(projections=src)
    result["total_matches"] = all(
        x["T"] + x["O"] == v["G"][i] and x["TW"] + x["OW"] == v["S"][i]
        for i, x in enumerate(src)
    )
    if not result["total_matches"]:
        return dict(result, excluded="projection_mismatch")
    result["logical_totals_match"] = all(
        logical[i][:2] == [x["T"], x["TW"]] for i, x in enumerate(src)
    )
    result["logical_link"] = result["logical_totals_match"] and all(
        x["grouping_verified"] for x in src
    )
    for k in keys:
        v[k] = [x[k] for x in src]
    result["source_delta"] = {k: _delta(v[k]) for k in keys}
    return result


def _cache(v):
    result = {}
    if {"Q", "D"} <= v.keys():
        require(all(d <= q for q, d in zip(v["Q"], v["D"])), "L2 misses exceed lookups")
        v["Q-D"] = [q - d for q, d in zip(v["Q"], v["D"])]
        if "M" in v:
            v["Q-M"] = [q - m for q, m in zip(v["Q"], v["M"])]
            result["flow"] = {k: _delta(v[k]) for k in ("M", "Q-D", "D", "Q-M")}
    if not {"G", "M"} <= v.keys():
        return dict(result, excluded="missing_cache_counts")
    require(all(m <= g for g, m in zip(v["G"], v["M"])), "L1 misses exceed reads")
    v["G-M"] = [g - m for g, m in zip(v["G"], v["M"])]
    if "T" not in v:
        return dict(result, excluded="unverified_read_split")
    if not any(v["T"]):
        return dict(result, excluded="no_target_read")
    miss = [[max(0, m - o), min(m, t)] for m, t, o in zip(v["M"], v["T"], v["O"])]
    change = _difference(miss)
    return dict(
        result,
        target_misses=miss,
        target_delta=change,
        sign=_common(change),
        other_delta=[_delta(v["M"]) - x for x in reversed(change)],
    )


def _execution(v, elapsed):
    if not {"B", "J", "L"} <= v.keys():
        return dict(excluded="missing_execution_counts")
    require(all(0 < j <= b for j, b in zip(v["J"], v["B"])), "invalid issue cycles")
    v["E"] = [b - j for b, j in zip(v["B"], v["J"])]
    if "A" in v:
        require(
            all(
                b <= a and a - wait >= j
                for a, wait, b, j in zip(v["A"], v["L"], v["B"], v["J"])
            ),
            "invalid active warp counts",
        )
    j, k = v["J"]
    changes = [_delta(v["E"]), _delta(v["L"])]
    changes.extend(v[key][1] * j - v[key][0] * k for key in ("E", "L"))
    sign = _common(changes)
    out = dict(
        changes=changes,
        normalized_denominator=j * k,
        sign=sign,
        equal_issue=j == k,
        supports_elapsed=bool(elapsed and sign == elapsed),
        fixed_issue_support=bool(elapsed and sign == elapsed and j == k),
    )
    if {"A", "U"} <= v.keys() and v["U"][0] == v["U"][1]:
        out["C"] = [bounds(*z) for z in zip(v["B"], v["J"], v["A"], v["L"], v["U"])]
        out["C_delta"] = _difference(out["C"])
    if {"b", "j", "j0"} <= v.keys():
        out["P"] = [
            interval(
                v["B"][i],
                v["J"][i],
                v["b"][i],
                v["j"][i],
                v["j0"][i],
                v["K"][i] if "K" in v else None,
            )[1]
            for i in range(2)
        ]
        out["P_delta"] = _difference(out["P"])
    return out


def _service(v, cache, wait, elapsed):
    result = dict(translation="unidentified", latency="unidentified")
    if not {"Q", "D", "DR", "DW"} <= v.keys():
        return dict(result, excluded="missing_service_counts")
    changes = {k: _delta(v[k]) for k in ("D", "DR", "DW")}
    result.update(delta=changes)
    if elapsed != 1:
        return dict(result, stop="no_paired_slowdown_for_service_test")
    if (
        cache.get("excluded") not in (None, "no_target_read")
        or not wait.get("fixed_issue_support")
        or "flow" not in cache
    ):
        return dict(result, stop="no_common_cache_and_wait_support")
    result["increased_read_demand_with_slowdown"] = (
        changes["D"] > 0 and changes["DR"] > 0 and changes["DW"] >= 0
    )
    return result


COUNTERS = {
    "G",
    "S",
    "M",
    "Q",
    "D",
    "DR",
    "DW",
    "B",
    "J",
    "A",
    "L",
    "U",
    "b",
    "j",
    "j0",
    "K",
    "a",
    "R",
    "profile_ns",
}


def _models(v, cache, wait):
    if not {"E", "L", "J", "G", "S"} <= v.keys():
        return dict(excluded="insufficient_joint_counts")
    result = analyze(
        v, cache.get("target_misses"), exposure=wait.get("C"), peak=wait.get("P")
    )
    power.annotate(result, v, cache.get("target_misses"))
    out = dict(models=result, necessary_increments=necessary_increments(result))
    out["lost_discrimination"] = power.transitions(result, out["necessary_increments"])
    if "F" in v and len(v["F"]) == 4 and "split_L2" in result:
        out["label_requirements"] = joint_requirements(
            v, cache["target_misses"], result["split_L2"]
        )
    return out


def _order(selection, record, mode, raw, logical, elapsed, binding_status="not_supplied"):
    pad = selection["pad"]
    expected = [0, pad] if mode == "forward" else [pad, 0]
    require(
        isinstance(raw, list)
        and len(raw) == 2
        and all(isinstance(x, dict) and _int(x.get("pad")) for x in raw)
        and [x["pad"] for x in raw] == expected,
        "wrong counter order",
    )
    points = raw if mode == "forward" else raw[::-1]
    for x in points:
        _identity(selection, record, x)
        require(_hash(x.get("capture_sha256")), "missing counter provenance")
        require(
            isinstance(x.get("counters"), dict)
            and x["counters"].keys() <= COUNTERS
            and all(_int(i) for i in x["counters"].values()),
            "invalid counters",
        )
    out = dict(order=expected, capture_sha256=[x["capture_sha256"] for x in points])
    for key, value in (("passes", 1), ("restores", 0)):
        if not all(_int(x.get(key)) and x[key] == value for x in points):
            return dict(
                out,
                excluded="not_single_pass" if key == "passes" else "restore_or_unknown",
            )
    if not all(x.get("verified") is True for x in points):
        return dict(out, excluded="missing_correctness")
    a, b = points
    if a["bases"] != b["bases"] or a["data_sha256"] != b["data_sha256"]:
        return dict(out, excluded="different_inputs_or_addresses")
    trials = record.get("timing", [])
    matches = [
        x["seed"]
        for x in trials
        if x["data_sha256"] == a["data_sha256"] and x["bases"] == a["bases"]
    ]
    timed = bool(matches) and all(x["bases"] == a["bases"] for x in trials)
    out.update(
        bases=a["bases"],
        data_sha256=a["data_sha256"],
        timed_identity=timed,
        matched_timing_seeds=matches,
    )
    v = {
        k: [a["counters"][k], b["counters"][k]]
        for k in sorted(a["counters"].keys() & b["counters"].keys())
    }
    if any(k in v and v[k][0] != v[k][1] for k in ("U", "K", "R")):
        return dict(out, excluded="inconsistent_device_limits")
    issued = _projection(points, v, logical)
    links.transfer(issued, binding_status)
    cache = _cache(v)
    elapsed = elapsed if timed else 0
    wait = _execution(v, elapsed)
    service = _service(v, cache, wait, elapsed)
    out.update(
        values=v,
        delta={k: _delta(y) for k, y in v.items()},
        global_requests=issued,
        cache=cache,
        execution=wait,
        service=service,
        quantities=_models(v, cache, wait),
    )
    return out


def _directions(boxes):
    """Opposite signs, an exact tie and an unidentified sign have different meanings."""
    if any(x is None for x in boxes):
        return dict(status="unavailable")
    allowed = [set(range(_sign(a), _sign(b) + 1)) for a, b in boxes]
    common = sorted(set.intersection(*allowed))
    if not common:
        status = "no_common_sign"
    elif all(len(a) == 1 for a in allowed):
        status = {-1: "decrease", 0: "equal", 1: "increase"}[common[0]]
    else:
        status = "unresolved"
    return dict(status=status, possible_common_signs=common, by_order=boxes)


def _joint(orders):
    if not all(
        k in orders and "excluded" not in orders[k] for k in ("forward", "reverse")
    ):
        return dict(excluded="need_two_qualified_orders")
    a, b = orders["forward"], orders["reverse"]
    if a["bases"] != b["bases"] or a["data_sha256"] != b["data_sha256"]:
        return dict(excluded="orders_have_different_bases_or_inputs")
    v = {k: x + b["values"][k] for k, x in a["values"].items() if k in b["values"]}
    if any(k in v and len(set(v[k])) > 1 for k in ("U", "K", "R")):
        return dict(excluded="orders_have_different_device_limits")
    cache, wait = {}, {}
    for key, names, target in (
        ("cache", ["target_misses"], cache),
        ("execution", ["C", "P"], wait),
    ):
        for name in names:
            if name in a[key] and name in b[key]:
                target[name] = a[key][name] + b[key][name]

    def both(key, field):
        return all(z[key].get(field, False) for z in (a, b))

    reversal = [k for k, x in v.items() if (x[1] - x[0]) * (x[3] - x[2]) < 0]
    separation = {
        k: [min(x[1], x[3]) - max(x[0], x[2]), max(x[1], x[3]) - min(x[0], x[2])]
        for k, x in v.items()
    }
    target = [row["cache"].get("sign", 0) for row in (a, b)]
    directions = {
        k: _directions([[x[1] - x[0]] * 2, [x[3] - x[2]] * 2]) for k, x in v.items()
    }
    for key, layer, field in (
        ("m", "cache", "target_delta"),
        ("o", "cache", "other_delta"),
        ("P", "execution", "P_delta"),
        ("C", "execution", "C_delta"),
    ):
        directions[key] = _directions([row[layer].get(field) for row in (a, b)])
    return dict(
        points=POINTS,
        directions=directions,
        timed_identity=all(z["timed_identity"] for z in (a, b)),
        sign_reversal=reversal,
        all_cross_deltas=separation,
        logical_link=both("global_requests", "logical_link"),
        target_miss_sign=_common(target),
        wait_sign=_common([row["execution"].get("sign", 0) for row in (a, b)]),
        wait_support=both("execution", "supports_elapsed"),
        fixed_issue_support=both("execution", "fixed_issue_support"),
        higher_service_demand=both("service", "increased_read_demand_with_slowdown"),
        quantities=_models(v, cache, wait),
    )


def explain(selection, record, binding=None):
    """Only the configuration is read by select(). No timed re-selection."""
    require(
        selection.get("status") == "selected" and selection["pad"] > 0,
        "paired evidence requires a nonzero selected pad",
    )
    fields(
        record,
        ("input_sha256", "pad", "target", "binary_sha256", "device", "sector_bytes"),
        ("timing", "orders", "artifacts"),
    )
    require(
        record["input_sha256"] == selection["input_sha256"]
        and _int(record["pad"], 1)
        and selection["pad"] == record["pad"],
        "layout identity mismatch",
    )
    require(
        isinstance(record["device"], str)
        and record["device"]
        and isinstance(record["target"], str)
        and record["target"]
        and _int(record["sector_bytes"], 1)
        and record["sector_bytes"] == selection["sector_bytes"]
        and _hash(record["binary_sha256"]),
        "invalid device, unit, target or binary",
    )
    timing = _timing(selection, record)
    elapsed = {"faster": -1, "slower": 1}.get(timing["direction"], 0)
    logical = [layout["six"] for layout in selection["fixed_geometry"]]
    raw = record.get("orders", {})
    require(
        isinstance(raw, dict) and raw.keys() <= {"forward", "reverse"}, "unknown order"
    )
    checked = links.check_binding(selection, record, binding)
    orders = {
        mode: _order(selection, record, mode, raw[mode], logical, elapsed, checked["status"])
        for mode in ("forward", "reverse")
        if mode in raw
    }
    distinct = footprints = None
    for row in orders.values():
        if not row.get("global_requests", {}).get("logical_link"):
            continue
        if distinct is None:
            distinct = labels(
                selection["access_input"],
                selection["sector_bytes"],
                [0, selection["pad"]],
            )
        row["values"]["F"] = distinct
        row["delta"]["F"] = _delta(distinct)
        if "target_misses" in row["cache"]:
            if footprints is None:
                footprints = links.block_reads(selection)
            row["cache"]["first_touch"] = links.first_touch(row, distinct, footprints)
            row["cache"]["label_requirements"] = requirements(
                distinct,
                row["values"]["T"],
                row["cache"]["target_misses"],
                row["delta"]["M"],
            )
    joint = _joint(orders)
    proof = selection["access_proof"]
    result = dict(
        selection_affected=False,
        rationale=decision.describe(selection),
        binding=checked,
        input_sha256=selection["input_sha256"],
        pad=selection["pad"],
        record_sha256=digest(record),
        binary_sha256=record["binary_sha256"],
        device=record["device"],
        target=record["target"],
        artifacts=record.get("artifacts", {}),
        timing=timing,
        orders=orders,
        joint=joint,
        structural=dict(
            reasons=proof["reasons"],
            **({"zero_comparison": proof["zero_comparison"]}
               if proof.get("zero_comparison", {}).get("excluded") else {}),
            **({"block_footprint": proof["block_footprint"]}
               if proof.get("block_footprint", {}).get("choice") else {}),
            logical_six=logical,
            resource_change=proof["selected_to_zero"],
            read_envelope=proof["Q"],
            allowance_lines=proof["allowance_lines"],
            extra_storage_bytes=proof["extra_storage_bytes"],
            geometry_basis=selection["geometry_basis"],
            geometries=proof["geometries"],
            sector_bytes=selection["sector_bytes"],
            line_bytes=selection["line_bytes"],
        ),
        limits=[
            "declared_provenance",
            "envelopes_do_not_imply_hits",
            "compatible_is_not_causal",
            "no_latency_or_TLB_identification",
        ],
    )

    from .wait_link import analyze as wait_evidence
    result["wait_link"] = wait_evidence(selection, result)
    result["chain"] = links.summary(result)
    return result
