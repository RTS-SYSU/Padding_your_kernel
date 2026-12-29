"""Optional raw-CSV check. Never forward the NCU duration to event classification."""

import csv
from fractions import Fraction
from hashlib import sha256
from pathlib import Path
import re

FIELDS = {
    "B": ("smsp__cycles_active.sum", "cycle"),
    "J": ("smsp__issue_active.sum", "cycle"),
    "A": ("smsp__warps_active.sum", "warp"),
    "L": ("smsp__warps_issue_stalled_long_scoreboard_pipe_l1tex.sum", "warp"),
    "b": ("smsp__cycles_active.max", "cycle"),
    "j": ("smsp__issue_active.max", "cycle"),
    "j0": ("smsp__issue_active.min", "cycle"),
    "ncu_ns": ("gpu__time_duration.sum", "ns"),
    "sm": ("device__attribute_multiprocessor_count", ""),
    "h": ("device__attribute_num_schedulers_per_multiprocessor", ""),
}


def require(cond, message):
    if not cond:
        raise ValueError("peak check: " + message)


def number(text):
    if not re.fullmatch(r"[0-9]+|[0-9]{1,3}(?:,[0-9]{3})+", text):
        return None
    return int(text.replace(",", ""))


def interval(B, J, b, j, j0, K=None):
    """Any activity-maximising scheduler vs. maximum of all non-issue counts."""
    require(all(type(x) is int for x in (B, J, b, j, j0)), "integer cycles")
    require(0 <= j0 <= j <= J <= B and j <= b <= B, "impossible extrema")
    lo = max(0, b - j)
    hi = min(B - J, b - j0)
    floor = lo
    if K is not None:
        require(
            type(K) is int and K > 0 and B <= K * b and J <= K * j, "scheduler budget"
        )
        # At most K SMSPs have work. Other members can use at most j issue cycles each.
        hi = min(hi, b - max(0, J - (K - 1) * j))
        floor = max(floor, -(-(B - J) // K))
    require(floor <= hi, "contradictory peak bounds")
    return [lo, hi], [floor, hi]


def difference(boxes):
    (l0, u0), (lp, up) = boxes
    return [lp - u0, up - l0]


def breadth(C, P, Q, K, growth):
    """At least n high-side SMSPs exceed *every* low-side non-issue count."""
    require(
        all(type(z) is int and z >= 0 for z in (C, P, Q, K)) and K > 0 and C <= P * K,
        "invalid capacity",
    )
    if growth is None:
        return dict(minimum=0, excluded="unbounded_growth")
    r = Fraction(*growth)
    require(r >= 1, "growth must include fixed work")
    a = (r.numerator * Q) // r.denominator
    p = max(0, C - K * a)
    n = (p + P - a - 1) // (P - a) if p else 0
    # The K boundary is conditional on a FIXED low-side peak cap Q.
    cap = max(0, (C - 1) // a) if a else (None if C else 0)
    return dict(minimum=n, ceiling=a, max_high_K=cap)


def paired(C, P, E, growth):
    """For every one-to-one pairing at least n pairs separate. No CTA limit."""
    require(
        all(type(x) is int and x >= 0 for x in (C, P, E)) and (P or not C),
        "invalid pair cap",
    )
    if growth is None:
        return dict(minimum=0, excluded="unbounded_growth")
    r = Fraction(*growth)
    require(r >= 1, "non-decreasing multiplier")
    extra = max(0, C - int(E * r))
    return dict(
        minimum=(extra + P - 1) // P if extra else 0, residual=extra, high_cap=P
    )


def spread(row, peak):
    exp = row["exposure"]
    if "C" not in exp or not exp["delta_E"] or not peak.get("K"):
        return
    high = int(exp["delta_E"] > 0)
    c = exp["C"][high][0]
    ratios = {"unit": [1, 1]}
    for label in ("monotone", "bounded"):
        for name in ("hits", "traffic"):
            source = row["spatial"].get(label, {}).get(name, {}).get("all_long")
            if source is not None:
                require(source["high"] == high, "inconsistent exposure direction")
                ratios[label + "_" + name] = source["growth"]
    out = peak["spread"] = dict(high=high, C_min=c, ratios=ratios)
    target = min(peak["b"][high] - peak["j0"][high], row["values"]["E"][high])
    out["paired"] = {
        k: paired(c, target, row["values"]["E"][1 - high], v) for k, v in ratios.items()
    }
    for label, K, key in (
        ("launch", peak["K"], "peak"),
        ("device", peak.get("device_K"), "device_peak"),
    ):
        if not K:
            continue
        p, q = peak[key][high][1], peak[key][1 - high][1]
        out[label] = {k: breadth(c, p, q, K, v) for k, v in ratios.items()}


def both(result):
    """For each high order, exceed every low scheduler in BOTH recorded orders."""
    if __package__:
        from .simultaneous import enrich
    else:
        from simultaneous import enrich
    enrich(result)
    if not result["comparable"]:
        return
    combined = result["joint"]
    orders = [result["orders"][mode] for mode in ("forward", "reverse")]
    sign = combined["separation"]["E"]["sign"]
    if not sign or not all("spread" in q.get("peak", {}) for q in orders):
        return
    if len(set(orders[0]["values"]["J"] + orders[1]["values"]["J"])) != 1:
        return
    high = int(sign > 0)
    high_orders = [high, high + 2]
    low_orders = [1 - high, 3 - high]
    records = [z["peak"] for z in orders]
    require(all(rec["spread"]["high"] == high for rec in records), "order direction")
    out = combined["spread"] = dict(high=high)
    ratios = {"unit": [[[1, 1]] * 4 for _ in range(4)]}
    for key in ("bounded", "monotone"):
        for g in ("hits", "traffic"):
            source = combined["spatial"].get(key, {}).get(g)
            if source is not None:
                ratios[key + "_" + g] = source["growth"]
    out["paired"] = {}
    for name, matrix in ratios.items():
        checks = []
        for i in high_orders:
            rec = records[i // 2]
            C = rec["spread"]["C_min"]
            P = min(
                rec["b"][high] - rec["j0"][high], orders[i // 2]["values"]["E"][high]
            )
            for j in low_orders:
                E = orders[j // 2]["values"]["E"][1 - high]
                checks.append(dict(high=i, low=j, **paired(C, P, E, matrix[i][j])))
        out["paired"][name] = dict(
            comparisons=checks, minimum=min(v["minimum"] for v in checks)
        )
    for scope, count, cap in (
        ("launch", "K", "peak"),
        ("device", "device_K", "device_peak"),
    ):
        if not all(r.get(count) for r in records):
            continue
        cells = records[0][cap] + records[1][cap]
        data = out[scope] = {}
        for name, matrix in ratios.items():
            limits = []
            for i in high_orders:
                h = records[i // 2]
                candidates = [
                    breadth(
                        h["spread"]["C_min"],
                        cells[i][1],
                        cells[j][1],
                        h[count],
                        matrix[i][j],
                    )
                    for j in low_orders
                ]
                # Compared to the largest admissible low-side count. This is
                # still the *same* set of high-side SMSPs for both comparisons.
                limits.append(
                    next((v for v in candidates if "excluded" in v), None)
                    or max(candidates, key=lambda x: x["ceiling"])
                )
            data[name] = dict(orders=limits, minimum=min(v["minimum"] for v in limits))


def inspect(raw, row, ids, scheduler=None):
    """ids in canonical layout order. Raw row IDs need not start at zero."""
    if "excluded" in row:
        return {"excluded": row["excluded"]}
    require(
        row["passes"] == [1, 1] and row["restores"] == [0, 0], "not a clean single pass"
    )
    lines = raw.decode("utf-8-sig").splitlines()
    table = list(csv.reader(s for s in lines if s.startswith('"')))
    if not table or not table[0] or table[0][0] != "ID":
        return {"excluded": "missing_raw_columns"}
    head, units, *data = table
    require(all(len(r) == len(head) for r in [units, *data]), "broken CSV")
    require(
        all(head.count(k) <= 1 for k in ["ID", *(h for h, u in FIELDS.values())]),
        "duplicate metric",
    )
    idcol = [number(r[0]) for r in data]
    require(None not in idcol and len(idcol) == len(set(idcol)), "invalid launch IDs")
    if ids is None:
        require(len(data) == 2, "expected two launches")
        ids = idcol if row["order"][0] == 0 else idcol[::-1]
    require(
        len(ids) == 2 and ids[0] != ids[1] and set(ids) <= set(idcol), "unmatched ID"
    )
    ix = [idcol.index(i) for i in ids]
    require((ix[0] < ix[1]) == (row["order"][0] == 0), "noncanonical ID order")
    fields = {}
    for key, (name, unit) in FIELDS.items():
        if name not in head:
            continue
        col = head.index(name)
        if units[col] != unit:
            continue
        vals = [number(data[i][col]) for i in ix]
        if None not in vals:
            fields[key] = vals
    for k in ("B", "J", "A", "L"):
        if k not in fields:
            return {"excluded": "missing_check_total_or_unit"}
        require(fields[k] == row["values"][k], "different launch or total " + k)
    out = {"ids": ids}
    if "ncu_ns" in fields:
        out["ncu_ns"] = fields["ncu_ns"]
        out["delta_ncu_ns"] = fields["ncu_ns"][1] - fields["ncu_ns"][0]
    if not {"b", "j", "j0"} <= fields.keys():
        out["excluded"] = "missing_scheduler_extrema_or_unit"
        return out
    device = (scheduler or {}).get("device") or {}
    K = device.get("K")
    out.update(K=K, b=fields["b"], j=fields["j"], j0=fields["j0"])
    hot, peak = [], []
    total = None
    if "sm" in fields and "h" in fields:
        require(
            all(v[0] == v[1] and v[0] > 0 for v in (fields["sm"], fields["h"])),
            "different device dimensions",
        )
        total = fields["sm"][0] * fields["h"][0]
        require(K is None or K <= total, "unavailable scheduler count")
        out.update(device_K=total, sm=fields["sm"][0], h=fields["h"][0], device_peak=[])
    for i, side in enumerate(["baseline", "compared"]):
        args = [fields[k][i] for k in ("B", "J", "b", "j", "j0")]
        h, p = interval(*args, K)
        if total is not None:
            out["device_peak"].append(interval(*args, total)[1])
        if K is not None:
            # With no measured lower bound on issue the old formula must agree exactly.
            old = device[side]["peak_empty"]
            require(interval(*args[:4], 0, K)[1] == old, "legacy peak mismatch")
        hot.append(h)
        peak.append(p)
    out.update(
        hot=hot, peak=peak, delta_hot=difference(hot), delta_peak=difference(peak)
    )
    spread(row, out)
    return out


def attach(result, upstream, mode, path, ids=None):
    row = result["orders"][mode]
    if "excluded" in row:
        return
    hashes = row["hashes"]
    raw = Path(path).read_bytes()
    require(sha256(raw).hexdigest() == hashes["log_sha256"], "log changed")
    if "csv_sha256" in hashes:
        raw = Path(path).with_suffix(".csv").read_bytes()
        require(sha256(raw).hexdigest() == hashes["csv_sha256"], "CSV changed")
    row["peak"] = inspect(raw, row, ids, upstream.get("scheduler"))
